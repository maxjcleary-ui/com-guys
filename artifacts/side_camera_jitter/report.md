# Side-camera jitter robustness prototype

**Branch:** `devin/prototype-side-camera-jitter`  
**Verdict:** keep, with prototype-scope limitations

## What was inspected

The public starter contract in `rc_sdk/rc_sdk/contract.py` and `rc_sdk/rc_sdk/policy.py` says each `/act` observation is schema v3 and includes `task_id`, a nonempty text `instruction`, current `images` and `goal` images for all three views (`wrist`, `left`, `right`), plus proprioception (`joint_pos`, `joint_vel`, `ee_pos`, unit quaternion `ee_quat`, and normalized `gripper`). No force or torque field appears in this public contract. Actions are six bounded joint deltas plus an absolute gripper target.

## Prototype

`policy/side_camera_find.py` implements a pinhole side-camera coarse finder that does **not** trust fixed extrinsics. It triangulates the two side detections, propagates the official ±1.5 cm / ±1.5° camera perturbation bounds through a deterministic 96-sample jitter ensemble, and returns:

- a coarse center,
- a containment radius in metres,
- ray residual,
- ensemble spread,
- depth,
- the jitter bounds used.

This is explicitly a handoff envelope for wrist-camera Method A, which remains the precision source. It is not a replacement for wrist servoing.

## Results

Synthetic projective benchmark, seeds 500-619 (final seeds 9000-9019 unused), 120 cases, ±0.7 px detection noise:

| metric | result |
|---|---:|
| envelope containment | 120/120 (100%) |
| naive fixed-extrinsic acquisition within 20 mm | 77/120 (64.2%) |
| center error mean / p95 / max | 18.5 / 30.9 / 40.8 mm |
| envelope radius mean / p95 / max | 59.0 / 68.2 / 78.7 mm |
| coarse_find runtime mean / p95 / max | 3.76 / 3.91 / 4.22 ms |

Interpretation: the simulation supports the brief's decision to use side cameras only as a coarse finder. It also shows that even “successful” triangulation is often too inaccurate for direct precision acquisition under the official perturbations. The cost of robust containment is a large wrist-search envelope, roughly 6 cm mean radius in this geometry.

## Tests

`python3 -m unittest tests.test_side_camera_jitter -v`: 4/4 passed.  
`python3 scripts/benchmark_side_camera_jitter.py`: completed and wrote source metrics plus artifacts.  
`python3 scripts/selftest.py`: 13 passed, 2 skipped, 0 notes; `CONTRACT ONLY` because this machine lacks `safetensors`, not because of this prototype.

## Evidence

- `jitter_benchmark.png` — histograms, error-versus-radius containment plot, XY envelopes, per-case source intervals.
- `representative_overlays.png` — synthetic left/right image-plane overlays for first, middle, and worst cases.
- `worst_case_geometry.png` — top-down and XZ ray geometry for worst case, seed 582.
- `metrics.json` — source summary metrics.
- `metrics.csv` — per-case source metrics.
- `benchmark.log` and `benchmark_stdout.txt` — run output.
- `test_output.txt` and `selftest_output.txt` — exact test logs.

## Limitations

This is synthetic projective geometry, not closed-loop simulator validation. It assumes correct left/right correspondences and centroid noise bounded at ±0.7 px; it does not test segmentation, reflections, occlusion, distractors, or the real wrist Method A. Camera perturbations are modelled independently per axis, which is conservative if the official ±1.5 cm bound is Euclidean. The envelope inflation coefficients are heuristic and validated against the same bounded jitter family, so they are not a proof of worst-case containment. No force/torque inference was tested because the public contract exposes no such fields.
