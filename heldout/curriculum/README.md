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
| `curriculum_two_screws_to_tray` | Pick two M16×50 screws from separate spawn regions. Both must be at rest in the tray. |
| `curriculum_screw_with_decoy` | Seat the shorter M16×50 while keeping the M24×70 decoy out of the bores. The two swap spawn regions on odd seeds. |

The six placement tasks are stock engine JSONs; mount this directory's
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
  --workers 5 --out heldout/out/oracle.jsonl
"$ENGINE/.venv/bin/python" -m unittest -v heldout.curriculum.test_curriculum
```

The first three levels are `none` (engine `nominal`: fixed fixture/cameras/room, no
clutter), `public` (unchanged organizer profile), and `mock` (local
`profiles/eval.json`: wider light/camera/fixture variation, up to four
clutter objects, alternate phrasing). The task's per-seed spawn jitter remains
active at every level, including `none`; use the same seeds for paired
comparisons. This is not the organizers' hidden eval distribution. It does
not randomize dynamics or gripper calibration. The local `hard` level
adds four independently switchable knobs on top of mock:

| Knob | Change |
| --- | --- |
| `yaw` | Up to ±180° spawn yaw on goal bolts instead of the task's default. |
| `posture` | Goal bolts draw lying, head-down standing, or leaning with weights 2:2:1. The engine can fall back to lying if a lean would collide. |
| `clutter` | Add two more SimReady distractors to each task's mock clutter pool, so every task can draw up to four objects. |
| `visual` | Up to 5 cm / 5° camera jitter, wider light azimuth/intensity, and stronger table tint. Negative control for the pose oracle; relevant to camera policies. |

`--levels hard --without posture` disables just that knob; repeat values
after `--without` to disable multiple. `--levels hard --ablate` runs hard
and four paired hard-minus-one cells; combine with `--tasks` to focus the
sweep. Seeds default to 0–9. Each parallel worker builds its own catalog
and engine eval profile; do not interleave differently configured catalogs
in one process because the engine stores the eval profile process-wide.
The M16×50 is the smallest bolt in either available SimReady kit; the smaller
M10 pieces in the held-out pack are nuts and washers.

The default scripted baseline uses privileged poses and joint IK, with
waypoints adapted from the demo recorder. It acts through the normal engine
step and limits, with protective stops enforced by default for this harness.
To compare a camera policy, add `--policy module:Class --weights /local/path`
and use a separate output file, with the same tasks, levels and seeds.
The class receives schema-v3 images, goal images, proprioception, and
instruction, not simulator state. The evaluator writes a success/failure table
and JSONL with score, progress, end reason and active knobs. Oracle rows also
record phase boundaries, pad contacts, pose/alignment, and a primary failure
category: protective stop (with limit) or timeout take precedence over grasp
miss, transit drop, and misplace/misalignment. A secondary drop can appear in
the trace even when a stop takes precedence. Phases are not inferred for
camera policies. This runner does not emulate transport latency, warmup, or
the judged container.

To replay a failure and save phase frames:

```sh
"$ENGINE/.venv/bin/python" -m heldout.curriculum.evaluate \
  --tasks curriculum_screw_insert --levels mock --seeds 4 \
  --screenshots heldout/out/replay --out heldout/out/replay.jsonl
```

For a paired controller experiment, add `--oracle-mode open-release`: it
changes only the insertion release and retreat aperture (0.28 → 0.55 on
the engine's normalized gripper scale), leaving the default baseline
available for comparison.

### Collision-checked regrasp

`--oracle-mode open-release-regrasp` keeps the wider release. For a standing
or steeply leaning bolt it tries alternative side-grasp directions, lifts,
sets the bolt down horizontally on the tabletop, and picks it up again from
above. For all starts in this mode it checks the held bolt and arm on the
way to the bore. The check samples joint-space segments in a copy of the
live MuJoCo scene with the bolt rigidly held. It permits gripper–bolt
contact and bolt–fixture contact on the final bore-entry segment. It's a
geometric filter, not a simulation of friction, slip, tracking or contact
forces: protective stops remain enabled. `planner_blocked` means no
candidate passed IK and clearance, not that every possible route is blocked.

Compare all three controllers on the same fresh seeds:

```sh
export RC_SAFETY_STOP=enforce OPENBLAS_NUM_THREADS=1
for mode in legacy open-release open-release-regrasp; do
  "$ENGINE/.venv/bin/python" -m heldout.curriculum.evaluate \
    --tasks curriculum_screw_insert curriculum_medium_bolt_insert curriculum_screw_with_decoy \
    --levels public mock hard --seeds $(seq 100 119) --workers 6 \
    --oracle-mode "$mode" --out "heldout/out/fresh-$mode.jsonl"
done
```

For a clip, add `--screenshots DIR --frame-stride 4` to a single-seed replay.
The numbered frames in `DIR/TASK_LEVEL_sSEED/` can be encoded with
`ffmpeg -framerate 5 -i DIR/TASK_LEVEL_sSEED/%04d.jpg -vf format=yuv420p clip.mp4`.

On seeds 100–119 across the three insertion tasks, success was 69/180
with legacy release, 115/180 with wider release, and 176/180 with wider
release and collision-checked regrasp. Each controller ran with protective
stops enforced. The four remaining failures were all hard starts: three
side lifts were blocked after a pad contacted the fixture, and one
bolt hung on a pad after set-down and never settled before the regrasp.
The checked controller hit no protective stops in this sweep.

## What failed

On ten paired seeds the legacy oracle succeeded on 10/10 hard lifts and
all three tray tasks, but on only 2/10 hard M16 insertions and 1/10 with a decoy.
Removing posture increased hard M16 insertion to 4/10, removing yaw to 3/10;
removing either visual or clutter changes left it at 2/10 for these seeds.
This is a small ablation of this pose oracle, not a conclusion about camera
policies.

Two separate failure paths showed up. In public seed 3 the M16 was aligned
at the mouth, but both pads still contacted it after opening, and it tilted
during retreat. The wider release improved M16 public insertion from 7/10
to 10/10 and M24 nominal insertion from 0/10 to 10/10. Under mock seed 4,
a gripper pad hit the fixture before release and tripped the 150 N TCP
stop. On hard seed 0 a head-down grasp produced an upside-down insertion
approach and wrist/fixture contact; the resulting TCP did not track its
target. Wider release improved hard M16 insertion from 2/10 to 4/10, but
did not solve the head-down approach or remove the M16 mock stops.

## Next comparisons

1. Keep lift and tray as sanity checks and use insertion as the controller
   stress test. Add a collision-checked side grasp or regrasp for head-down
   starts, then rerun on fresh seeds with stops still enforced.
2. Compare modular perception + IK (test part and fixture pose errors
   separately), image-conditioned imitation on score-verified demonstrations,
   and a fine-tuned VLA. Match training demo counts and evaluation seeds; hold
   out seed ranges, rooms and geometries from training; report per-task success,
   stop rates, time and inference latency. Use the mock profile as a stress
   test, not a source of training examples for that comparison.
3. Before RL or a sim-to-real claim, add a reset/step training wrapper and
   calibrate friction, mass and grip/actuation latency against real data.
   Start with the lift and tray tasks, then add contact-aware insertion.
