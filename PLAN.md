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

Use the organizers' harness as given: their engine plus `rc_runner.practice`. Do not write a new harness and
do not edit anything in the contestant pack. (`tools/eval_modular.py` is a quick debug aid only; reported
numbers come from the given harness.)

C=/Users/christian/reality-check/reality-check-contestants, R=<your policy clone>, ports per session below.
All three commands run outside the Bash sandbox (port binding and CGL rendering are blocked inside it).

    (cd $C/engine && MUJOCO_GL=cgl .venv/bin/python -m rc_engine --port $EP)              # the given engine
    (cd $R && RC_WEIGHTS_DIR=$R/policy/modular PYTHONPATH=$R:$R/rc_sdk \
       /private/tmp/claude-501/evalenv/bin/python -m rc_sdk --port $PP)                    # your policy, rc_sdk server
    (cd $C/runner && .venv/bin/python -m rc_runner.practice --engine http://127.0.0.1:$EP \
       --policy http://127.0.0.1:$PP --tasks bolt_to_tray,bolt_and_nut_to_fixture --seeds <split> --judged)

Restart the policy server after every code change. Report per task: successes, mean points, protective stops
(must be 0), from the runner's JSON. Same seeds for baseline and candidate; a gain counts only if it holds
across seeds.

Ports: orchestrator 8090/8080, tray-robust 8091/8081, fixture-align 8092/8082, hidden-gen 8093/8083,
vla 8094/8084.

## Data split (do not mix)

| Split | What | Use |
|---|---|---|
| dev | engine seeds 0-7, both public tasks | debugging, tuning allowed |
| test | engine seeds 100-107, both public tasks | the reported comparison only; never tune on it |
| train | engine seeds 1000+ (scripted-policy rollouts, journals) | VLA / learned-model data only |
| video benchmark | `/Users/christian/reality-check/videos/bolt_to_tray_s0.mp4` (seed 0, fail, 1200 frames), `bolt_to_tray_s2.mp4` (seed 2, success, 269 frames); 1920x360 = left/wrist/right 640x360 tiles, 20 fps | benchmark and visual reference only, never training |
| held-out tasks, tune | `heldout/hidden_gen/tune_*.json` (7 files, below) | grounding/routing fixes may be driven by these |
| held-out tasks, test | `heldout/hidden_gen/test_*.json` (5 files, below) | reported generalisation number only; never tune on it |

Held-out suite (`heldout/hidden_gen/`, engine `--task-packs`, visibility public so all 12 mount at once; organizers'
task-pack format, engine unchanged). Seeds 0-3 for every task. Each file has a pool of 2-4 phrasings drawn per seed.

| File | Phenomenon | Split |
|---|---|---|
| tune_nut_to_tray | M30 nut to tray, lying or on edge | tune |
| tune_washer_tray_leave_bolt | washer to tray, "leave the bolt" exclusion, M24 decoy | tune |
| tune_washer_on_standing_bolt | washer over a standing M30 bolt (`on` goal) | tune |
| tune_bolt_and_nut_to_tray | two parts to tray, "then the nut" ellipsis | tune |
| tune_nut_to_hex | M30 nut to its pocket, "align ... with its matching pocket" | tune |
| tune_bolt_to_bore | M30 bolt to its bore, no size named | tune |
| tune_smaller_part_to_tray | generic noun + relative size, M24 vs M36 nut, decoy | tune |
| tune_smaller_bolt_to_tray | two bolts (M16 target, M30 decoy) laid out along x, smaller/M16/shorter phrasing (added 08:45 for the two-bolt class) | tune |
| test_bolt_to_bore | M24 bolt to its bore, "align this fastener with its matching hole" | test |
| test_larger_bolt_to_tray | larger/bigger/longer of two bolts to tray, decoy | test |
| test_nut_hex_and_washer_tray | M24 nut to pocket + washer to tray | test |
| test_fastener_to_tray | "fastener"/"part"/"piece of hardware" = M36 nut, to tray | test |
| test_ring_to_bin_leave_nut | "ring"/"bin"/"container" wording, nut decoy | test |

Split hygiene: the test phrasings were traced once through the text router (`tools/route_trace.py`) before any
fix, while writing the suite. After that only tune files are traced, and no vocabulary is added from test phrasings.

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
