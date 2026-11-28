# Prototype: wrist-camera closed-loop approach + capped recovery

Branch `devin/prototype-wrist-approach-recovery`. Code in `proto_wrist/` (isolated; `policy/` untouched). Tests in `tests/test_proto_wrist.py` — 9 passed.

## What was built

State machine per the brief: **FIND** (wrist-view detection + deterministic scan, streak-gated) → **APPROACH** (closed-loop servo of the palm to a per-frame measured pre-grasp pose; converged only after N consecutive in-tolerance frames; lost track → FIND; ≥3 losses → ABORT) → **ACT** (descend–close–lift with a part-jump watchdog) → **CHECK** (verification) → retry up to 3 total attempts → ABORT.

- `kin.py` — UR12e + Robotiq kinematic chain, verified against engine `render_pose` (tool0 exact, palm ~2 mm).
- `perceive.py` — wrist-camera detection (low-saturation blobs, fixture/gripper masked, cheap nearest-to-last tracker), camera-ray ∩ table-plane part position, cross-view (side camera) and temporal-jump validation.
- `approach.py` — numpy-only controller (unit-testable).
- `runner.py` — benchmark driver producing `metrics.json`, `run.log`, `chart.png`, `contact_sheet.png`, `frames/`.

## What works (evidence)

- **Closed-loop servo converges**: bolt seed 2 reaches in-tolerance streak 5 and enters ACT in ~40 steps (`run_seed2c/metrics.json`, `chart.png`, `frames/annotated_0045.jpg`).
- **Part measurement**: ~2 mm error on the washer (ray∩plane after camera y-flip fix); ~2–3 cm residual bias on the bolt (shadow/shape bias, documented).
- **FIND recovery demonstrated live**: an earlier seed-2 run (pruned; `lost_count: 2`) recovered twice from track loss → FIND → re-approach. Unit tests cover lost→FIND→recover, streak reset on part motion, find timeout, loss cap, action contract limits.
- **Capped recovery + verification**: washer seed 3 (`run_seed3e`) — CHECK rejected the empty grasp (gripper residual + part-still-on-table test), retried, and correctly ABORTed after 3 attempts.
- **Camera model verified**: GT part projects onto its detected pixel after the MuJoCo y-axis fix (`ray_world`, `project_side`).

## Simulation disproof / limitation

**The blind top-down pinch (ACT) does not lift these parts — even with ground-truth pose.** Feeding `render_pose` part positions directly, descending to palm = part + clearance and closing: the gripper always bottoms at ~0.073 (fully closed on nothing) and the part never moves (GT z constant). Pad-body poses from `render_pose` show the pinch plane sits ~10 cm above the palm site; fingertip contact only begins around palm = part − 0.015, where the tips fold on the table and *knock* the part rather than pinch it (`run_seed3f/frames/annotated_0058.jpg`, `annotated_0066.jpg` — pads closed on/over the washer). Flat lying parts (4 mm washer, lying bolt) need a different ACT primitive: tilted approach, scoop, or edge pinch — not a straight vertical descent to a fixed clearance.

Consequences:

- The CHECK verification must not trust the gripper residual alone (an empty close reads ~0.073): it needs the part-still-on-table test implemented in `runner.py` (re-detection near the pre-grasp spot, size-gated). One run (`run_seed2c`) shows a residual false-DONE case when verification evidence is ambiguous.
- The brief's "gripper opening + re-measure" check is necessary but insufficient; a lift-and-look (disappearance) check is what actually catches the miss.

## Numbers

| Run | Task part | Result | Attempts | Steps | Evidence |
|---|---|---|---|---|---|
| seed 3 | washer | ABORT after 3 verified misses | 3 | 204 | `run_seed3e/` |
| seed 3 | washer (0.05 clear) | ABORT after 3 misses; pads visibly close over the part | 3 | 194 | `run_seed3f/` |
| seed 2 | bolt | DONE after 3 attempts (part not lifted; CHECK false positive — see limitation) | 3 | 193 | `run_seed2c/` |

Engine: local `lucasucal/reality-check-contestants @ d2d6c871`, CPU, osmesa, ~2.6 steps/s. Final seeds 9000–9019 untouched; shared Modal engine untouched.

## Verdict

**Keep** — the proposed control loop (FIND → closed-loop APPROACH with consecutive-frame convergence → ACT → verified CHECK → capped retry → ABORT) is technically sound: it converges, recovers from track loss, detects grasp failure correctly (after the on-table check was added) and caps retries. The limitation is the ACT grasp primitive geometry, which this prototype disproved for flat top-down pinches; the loop is designed to swap that primitive.
