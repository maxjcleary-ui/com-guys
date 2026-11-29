# Data for the VLA approach (exp/vla)

Data never goes in git. Everything below lives in `/private/tmp/claude-501/vla-data/` unless named.

## Inventory

| Source | What it holds | Use |
|---|---|---|
| `videos/bolt_to_tray_s0.mp4`, `_s2.mp4` (`/Users/christian/reality-check/videos/`) | 1920x360 = wrist/left/right 640x360 tiles, 20 fps. s0 = seed 0, fail, 1200 frames; s2 = seed 2, success, 269 frames | **Benchmark and visual reference only. Never training.** Seeds 0 and 2 are in the dev split anyway. |
| `sim-check/` (practice bundle) | One step-0 observation: `reset.json` (full obs incl. base64 images, proprio, instruction "Set the bolt down in the tray."), current and goal JPEGs for the three views | Format reference and adapter unit test only. One frame, no actions. |
| Runner journals (`rc_runner.practice --journal-dir`) | Per episode: task, seed, outcome, per-step actions, packed simulator state, image **digests**. Practice journals keep no image bodies and no per-step proprio | Labels: episode_id -> seed, outcome, steps. Joined with the recorder below. |
| Recorder (`tools/vla/recording_policy.py`) | The scripted `ModularPolicy` served by rc_sdk, logging what it receives and returns: 320x180 JPEGs of the three views every 2 sim steps, proprio, instruction, returned action chunk, internal stage/attempts | **The training data.** Driven by the organizers' runner on train seeds only. |
| Devin's `devin/1795877592-demo-recorder` (`tools/record_demo.py`) | Lying-M30-bolt -> tray demos built from the engine's true poses, as gripper waypoints relative to part/seat. No images | Not used for the VLA: privileged state, one start pose. Useful as a cross-check of grasp poses. |
| `tools/extract_mt3_demo.py` on `origin/submit/mt3-v1` | Extracts close/release waypoints from an episode tar (state.npy, action.npy) of the real-arm dataset | Not used directly. Points at the real-arm dataset below. |
| Reality Check dataset `w3joe/reality-check-dataset` (HF, MIT, given at kickoff) | 93 real-arm episodes, LeRobot v3, 20 Hz, 640x360 x3, state = 6 joints + gripper, action = next absolute joints + gripper | Optional co-training later (real visuals differ; absolute-position actions). Not in the first run. |

## What we built

`tools/vla/rollout.sh`-style batches (script in the data folder) run the recorder through the
organizers' runner: `--judged --max-steps 600` (tray) / `900` (fixture), seeds 1000+, 5 seeds per batch,
engine port 8094, policy port 8084. Successes take about 36 s of wall time, capped failures about 67 s.

`tools/vla/build_dataset.py` joins recorder output with journals and writes a LeRobot dataset:

| Key | Content |
|---|---|
| `observation.images.camera1/2/3` | wrist / left / right, 180x320 RGB |
| `observation.state` | 6 joint_pos + gripper opening |
| `action` | joint_delta summed over 2 sim steps (6) + gripper target (1); 10 Hz frames |
| `task` | instruction |

## Splits (do not mix)

| Split | Seeds | Notes |
|---|---|---|
| train | 1000+, `seed % 10 != 9` | Successes only. Each episode relabelled with a training phrasing (public pool minus held-out, plus our own paraphrases). Success after a retry is tagged `recovery`. |
| val | 1000+, `seed % 10 == 9` | Original pool wording. New-wording check: swap in the held-out phrasings ("Carry the X over to the tray.", "Set the X down in the tray."). |
| test | 100-107 | Reported comparison only, through the organizers' harness. Refused by the builder. |
| dev | 0-7 | Debugging. Refused by the builder. |
| videos | seeds 0, 2 | Benchmark only. |

## Known limits of this data

- It contains only what the scripted policy already solves: washers and lying bolts. Standing and
  leaning bolts fail under the current policy, so they are missing. Fixture successes are rare (~1/8).
  Re-run the recorder on `exp/tray-robust`'s policy when it lands (`PYTHONPATH` at that clone).
- Every tray scene has one target part, so a model can ignore the text. A pass on new wording does not
  show that it finds the named part; that needs scenes with distractors (hidden-gen task packs).
