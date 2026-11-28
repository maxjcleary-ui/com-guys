# Prototype: offline segmentation for Find and Check

Branch: `devin/prototype-find-check-segmentation` — speculative prototype, no PR.

## Verdict: blocked for real-model runtime; interface + logic validated on CPU

## What was built

- `policy/segmentation.py`
  - `SegmentationBackend` protocol — the heavyweight segmenter interface, used
    by Find and Check only (Approach/Act never touch it; audit trail in
    `FindCheckSegmenter.calls`).
  - `Sam3Backend` — loads SAM 3 (`transformers >=5.22.2`, `Sam3Model`/
    `Sam3Processor`) strictly from `<RC_WEIGHTS_DIR>/sam3/`: sets
    `HF_HUB_OFFLINE`/`TRANSFORMERS_OFFLINE` before import and passes
    `local_files_only=True`. Missing weights/torch raise
    `OfflineModelUnavailable` — no fetch, no silent fallback.
  - `FindCheckSegmenter` — runs the backend on both side views and applies
    cross-view rejection: a candidate is kept only if a geometrically
    consistent candidate (normalised `cy` within 0.10, height ratio within
    50%) exists in the other view. Horizontal position is free (uncalibrated
    parallax). Reflections glint in one view only, so they are rejected.
  - `StubBackend` — brightness-blob segmenter for CPU tests; deliberately the
    same weak signal as today's policy, so it is fooled by the same
    reflections and exercises the rejection path.
- `scripts/test_segmentation.py` — 8 stdlib `unittest` tests, all passing.
- `scripts/segmentation_evidence.py` — generates reflective-failure frames and
  writes overlay PNGs + `metrics.json`.

## Blocker (exact)

- This VM has **no GPU** (`nvidia-smi` absent) and **no torch/transformers**
  installed; `facebook/sam3` on HF is **manually gated** (prior session
  confirmed anon 401), and no SAM 3 weights are packaged on this machine, so
  real-model frames could not be run here. Per task rules, runtime results
  are not faked — `Sam3Backend.load()` is tested to fail closed
  (`OfflineModelUnavailable`) rather than fetch.
- Prior org measurement (H100 outpost, `devin-76f817…`): SAM 3 bf16 ≈ 59
  ms/image warm; viable for Find/Check cadence. Rerun
  `segmentation_evidence.py` with `Sam3Backend` on the `modal-h100` outpost
  once `/weights/sam3/` is packaged.

## Simulation vs. the brief

- Cross-view rejection does work as proposed: on the synthetic
  `reflective_failure` scene, the bolt is accepted in both views and the
  left-only specular blob is rejected (see overlays). The clean scene accepts
  with 0 rejections.
- Caveat the brief under-specifies: because side cameras are uncalibrated,
  the check is weak — any bright distractor at a similar height in both views
  will survive. Real-camera validation on the H100 is needed before trusting
  it against actual MuJoCo reflections.

## Tests

`python3 -m unittest scripts.test_segmentation` — **8/8 PASS** (0.02 s):
interface/call-scoping, cross-view accept/reject, vertical and size
mismatch rejection, stub on synthetic frames, SAM 3 offline fail-closed
(two cases).

## Evidence (`evidence/segmentation/`)

- `reflective_failure_find_left_overlay.png` / `..._right_overlay.png` —
  bolt ACCEPT (green), reflection REJECT (red).
- `reflective_failure_check_*_overlay.png`, `clean_*_overlay.png` — same
  for the Check stage and clean scene.
- `*_raw.png` — input frames.
- `metrics.json` — accepted/rejected counts, reject reasons, per-call ms
  (stub backend, CPU: 3–6 ms/call).
