# Overnight plan, 2026-11-29 (submissions close 12:30 GMT)

Goal: total score >= 80 (leader at 18:10 was 77.3; our best 12.77, run #120). One accepted submission per hour.
This file is the plan of record. Every session reads it first; the orchestrator updates it after each result.

## Verified constants (02:20, engine pack a4979fc, contestants/SAFETY.md)

| Limit | Engine | Policy (`policy/modular/motion.py`) | OK |
|---|---|---|---|
| J1 | HOME ± 90° | `LOW/HIGH[0]` = HOME ± π/2, 0.02 rad inset in `clear()` | yes |
| J3 elbow (index 2) | [-160°, -30°] | `deg2rad(-160)`, `deg2rad(-30)`, 0.02 rad inset | yes |
| Box planes | z>=-0.20, -0.60<=y<=0.45, -0.50<=x<=0.95, every UR joint origin | -0.19 / -0.59 / 0.44 / -0.49 / 0.94 | yes |
| Flange speed | 0.6 m/s stop | `FLANGE_SPEED` 0.45 (0.19 near) | yes |
| Step clamp | 0.05 rad/step | line() steps <= 0.028 rad | yes |
| HOME_Q, TABLE_Z | engine HOME_Q, table z -0.187 | identical | yes |

Run #212 (0.00) was `submit/mt3-v1`, a different policy; it never stopped on a limit (all reps MISSED at 1200
steps). Do not submit anything that has not passed the local check below.

## Baseline (075cfdd = submit/modular-v1.2, judged 12.77)

Local, new pack, bolt_to_tray seeds 0-7: 6/8 (fails: seed 0 bolt leaning on fixture, seed 6 bolt standing).
bolt_and_nut_to_fixture: judged 0.92; local numbers to be filled by the fixture session.
Hidden tasks (75% of total, weight 1.5 each): ~0.

## Evaluation protocol (every approach reports this, against the baseline)

- Engine: `/Users/christian/reality-check/reality-check-contestants` (pack a4979fc). Python:
  `/private/tmp/claude-501/evalenv/bin/python` (mujoco 4.0.1, scipy, opencv). Rendering needs
  `MUJOCO_GL=cgl` and must run outside the Bash sandbox (CGL needs a CoreGraphics connection).
- `tools/eval_modular.py --pack <engine dir> --task <task> --seeds 0 1 2 3 4 5 6 7` (add `--task-file` for
  held-out tasks). Report per task: successes/8, mean score, protective stops (must be 0).
- Same seeds for baseline and candidate. A gain counts only if it holds across seeds, not one lucky run.

## Approaches (parallel, one session each, branch `exp/<name>` off `overnight/v3`)

1. `exp/tray-robust`: tray pick-and-place for every start pose (standing, leaning bolts; nuts; several parts).
2. `exp/fixture-align`: bolt into bore, nut into pocket (the "align this fastener" task); build on Devin's
   `devin/fixture-insertion-reorient`, `devin/yaw-sweep-preflight`.
3. `exp/hidden-gen`: a held-out task suite like the 4 hidden tasks (instructions + task files), grounding fixes.
4. `exp/vla`: small VLA (SmolVLA) fine-tuned on demos rolled out by the scripted policy; Modal for training.

## Submission rule

Each hour: take the branch with the best local protocol result that beats the current submitted one,
confirm one seed locally, push `submit/overnight-<hh>`, submit, confirm the run registers, log it in
OVERNIGHT_LOG.md.

## Open blockers

- Modal is not signed in on this Mac (no ~/.modal.toml): `modal token new`, or route training through Devin.
- The local checkout `/Users/christian/reality-check/com-guys` is read-only to Claude; work happens in clones
  and is pushed to GitHub.
