# Held-out mock tasks, extra SimReady parts and FLUX synthetic data

Our own guesses at hidden-style tasks, for testing the policy on things it has not been tuned on.
They are **not** the organisers' hidden tasks. Nothing here is part of the submitted policy.

## What's here

| Path | What it is |
|---|---|
| `packs/mock_a`, `mock_b`, `mock_c` | Three task packs, 4 hidden-style tasks each (`wire_id` 1–4), plus `profiles/eval.json` (mock judging profile) and `parts/` (16 extra SimReady parts) |
| `scripts/convert_extra.py` | Converts SimReady Hardware USD packages into the engine's OBJ + manifest format |
| `scripts/make_packs.py` | Writes the three packs (edit this to add tasks) |
| `scripts/render_dataset.py` | Resets every task × seed in the engine, saves the 3 camera views + ground-truth poses |
| `scripts/flux_modal.py` | FLUX.2 [klein] 4B on a Modal GPU: restyles rendered frames (rooms, light, surfaces) |
| `scripts/bfl_edit.py` | FLUX 3 Image via the Black Forest Labs API (paid credits, needs `BFL_API_KEY`) |
| `scripts/gallery.py` | One HTML page with renders, FLUX variants and labels |
| `scripts/heldout_eval.py` | Scores a running policy on public + mock tasks with the judges' weighting |

## Extra parts (SimReady Hardware, CC-BY-4.0, rev `827f45c`, nylon variant)

The public kit has 13 parts. These 16 sizes are new and are used as look-alike decoys and clutter:

| Kind | New sizes | Why |
|---|---|---|
| Bolts (ISO 4017) | M18x55, M22x65, M27x80 | M22 fits `bore_m24`, M27 fits `bore_m30`: real size traps |
| Nuts (ISO 4032) | M10, M14, M18, M22, M27, M33 | M22/M27/M33 sit loosely in the hex pockets |
| Washers | M10, M14, M18, M22, M24, M27, M30 | look-alikes of the M33 washer |

Engine hooks: the task's `part_manifest` adds them to a task, and the eval profile's `clutter_parts` adds them to any task, public ones included.

## Task grid

Seats: tray, holes `bore_m16`/`bore_m24`/`bore_m30` (20/28/35 mm), pockets `hex_m24`/`hex_m30`/`hex_m36`.

| Pack | Task | Goal | What it tests |
|---|---|---|---|
| a | `mock_larger_bolt_m27_trap` | M30x100 → `bore_m30` | size discrimination; M27 decoy also fits |
| a | `mock_larger_nut_m22_trap` | M24 nut → `hex_m24` | near-size nut decoy |
| a | `mock_washer_then_bolt` | M33 washer → `bore_m30`, then bolt through it | ordered, stacking |
| a | `mock_two_bolts_two_holes` | M16 → `bore_m16`, new M22 → `bore_m24` | two goals, unseen part as a goal |
| b | `mock_three_bolts` | all 3 public bolts → their holes | three goals |
| b | `mock_stand_bolt_in_tray` | new M18x55 standing in tray | pose goal, unseen part |
| b | `mock_washer_on_standing_bolt` | M33 washer over a standing M30 bolt | part-on-part |
| b | `mock_largest_nut_m33_trap` | M36 nut → `hex_m36` | M33 decoy fits `hex_m30` |
| c | `mock_leaning_nut_m30_pocket` | M30 nut → `hex_m30` | on-edge starts, M27 decoy |
| c | `mock_bolt_m24_vs_m22` | M24x70 → `bore_m24` | M22 decoy fits same hole |
| c | `mock_two_nuts_ordered` | M24 → `hex_m24`, then M36 → `hex_m36` | ordered |
| c | `mock_washer_to_tray_many_washers` | M33 washer → tray | 4 look-alike washers as clutter |

Mock eval profile: fixture ±6 cm / ±30°, camera ±3 cm / ±3°, wider light, all 4 rooms, up to 4 clutter parts touching.

## Run the sim with a pack (Modal)

```sh
RC_TASK_PACK=mock_a modal deploy tools/modal_engine.py   # one pack at a time (wire ids 1–4 must be unique)
curl https://<you>--rc-engine-engine.us-east.modal.run/tasks   # public tasks + 4 mock tasks
```

Locally: `cd engine && MUJOCO_GL=egl PYTHONPATH=. .venv/bin/python -m rc_engine --task-packs ../../com-guys/heldout/packs/mock_a`.

## Dataset + FLUX

```sh
# from the contestants repo's engine/ (its venv has mujoco)
MUJOCO_GL=egl PYTHONPATH=. .venv/bin/python ../../com-guys/heldout/scripts/render_dataset.py \
    ../../com-guys/heldout/packs/mock_a ../../com-guys/heldout/out/mock_a 4 eval
# → out/mock_a/<task>_s<seed>_{left,right,wrist}.jpg + <task>_s<seed>.json (instruction, room, world pose of every part)

cd heldout && modal run scripts/flux_modal.py --src out/mock_a --dst synth/mock_a --per-image 3
python scripts/gallery.py   # → gallery.html
```

FLUX.2 [klein] 4B is Apache-2.0 and ungated (no HF token). It runs on an L40S at about 1 s per image. It keeps
part positions well, but it sometimes recolours the fixture or adds objects, so review frames (gallery) before
using them as labelled training data. Use FLUX offline only; never in the submitted policy.

**BFL API (FLUX 3 Image).** Same job through our Black Forest Labs account. It costs credits (logged as `cost` in
`index.jsonl`, 1 credit = $0.01), so start with one frame:

```sh
python scripts/bfl_edit.py --credits                                   # remaining balance
python scripts/bfl_edit.py --src out/mock_a --dst synth_bfl/mock_a --limit 1 --per-image 1
```

Training later: FLUX 3 Action (open 7B world-action model, `black-forest-labs/flux-action`) fine-tunes on
demonstrations (frames + actions). It needs a custom UR12e head; check its licence before it goes into `/weights`.

## Eval

```sh
# engine with a pack on :8090, your policy server on :8080 (python -m rc_sdk in your policy repo)
cd <contestants>/runner && PYTHONPATH=. .venv/bin/python ../../com-guys/heldout/scripts/heldout_eval.py \
    --engine http://127.0.0.1:8090 --policy http://127.0.0.1:8080 --profile eval --seeds 0-3
```

It uses the organisers' runner: one mean per task, hidden tasks weighted 1.5×. Run all three packs plus public after every policy change and keep the scores.

Faster in-process run of a class policy with an MP4 (left + right view) per episode, no HTTP:

```sh
cd <contestants>/engine && MUJOCO_GL=egl PYTHONPATH=. .venv/bin/python ../../com-guys/heldout/scripts/eval_inprocess.py \
    --repo <policy checkout> --policy policy.modular:ModularPolicy --weights <policy checkout>/policy/modular \
    --packs ../../com-guys/heldout/packs/mock_a --tasks bolt_to_tray,mock_larger_bolt_m27_trap --profile eval --out out/eval
```

`scripts/perception_check.py` scores the modular policy's `perceive()` against ground truth without moving the arm, on sim
frames or (with `--images`) on their FLUX restyles.

## Adding parts

```sh
hf download projectsim/simready-hardware --repo-type dataset --revision 827f45cdffe63ae699351fdba58c50de73e4d40a \
    --include "packages/nut_iso4032_m10x1p5_nylon/*" --local-dir heldout/dl
python heldout/scripts/convert_extra.py heldout/dl heldout/extra_parts   # needs usd-core trimesh fast-simplification scipy
python heldout/scripts/make_packs.py                                      # copies extra_parts into each pack
```

## Pack mock_d — decoy/distractor scenes

Four mock tasks built only from the engine's built-in 13-part kit (no extra OBJs). Each spawns look-alike
distractors whose `decoys` entries fail the episode if they land in a scored seat:

| Task | Goal | Distractors |
|---|---|---|
| `mock_bolt_tray_decoys` | bolt_m30x100 → tray | bolt_m24x70, bolt_m16x50 (must stay out of the tray) |
| `mock_nut_hex_decoys` | nut_m24 → hex_m24 | nut_m30, nut_m36 (fit other pockets — size trap) |
| `mock_washer_tray_lookalikes` | washer_m33 → tray | washer_m20, washer_m16 |
| `mock_bolt_bore_decoy` | bolt_m24x70 → bore_m24 | bolt_m16x50 (fits bore_m16) |

`profiles/eval.json` adds built-in-kit clutter (no part manifest needed).

## Stage scoring and mid-episode disturbances — `scripts/eval_stages.py`

Same run interface as `eval_inprocess.py`, plus:

* `--disturb 'PART@step:N|stage:NAME[,dx,dy[,dyaw_deg]]'` (repeatable): teleports a part mid-episode.
  `stage:` triggers use the harness stage the policy is in — read from the optional `policy.stage`
  attribute and mapped to understand/find/approach/act/check (`harness_stages.DEFAULT_STAGE_MAP`,
  override with `--stage-map file.json`). Policies without `.stage` report `unreported`.
* `--frames`: writes a labelled before/after camera JPEG per disturbance event.
* Every result adds `stages` (per-stage first step, step count, act seconds, stage order, raw→mapped
  stage map), `failure_stage`, `disturbances` (measured before/after poses + displacement),
  `disturbances_unfired`, `decoys_clear`, `goals_met`, `violations`.

Unit tests (no engine needed): `python -m pytest heldout/tests/test_stages.py`.

Example (engine checkout, CPU rendering):

```sh
MUJOCO_GL=osmesa PYTHONPATH=. .venv/bin/python <com-guys>/heldout/scripts/eval_stages.py \
    --repo <com-guys> --policy policy.modular:ModularPolicy --weights DIR \
    --packs <com-guys>/heldout/packs/mock_d --tasks bolt_to_tray,mock_bolt_tray_decoys \
    --profile public --seeds 4 --out OUT \
    --disturb 'bolt@stage:approach,0.08,-0.05,20' --disturb 'bolt@stage:act,0.05,0.04' --frames
```

Note: `stage:`/`step:` triggers are evaluated at observation boundaries — with chunked actions a
disturbance lands on the first obs at or past the trigger, not mid-chunk.
