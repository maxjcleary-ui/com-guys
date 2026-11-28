# Reality Check policy starter

Copy this folder into a new public GitHub repository; it becomes your policy
project. Rules and limits are in [`contestants/RULES.md`](../contestants/RULES.md),
the full submission guide in [`contestants/SUBMIT.md`](../contestants/SUBMIT.md)
and the HTTP contract in [`docs/api.md`](../docs/api.md).

## The path

1. **Edit `policy/example.py`.** `load()` reads your model from `/weights`
   (your Hugging Face snapshot, mounted read-only); `act(obs)` returns one
   action per control step. `manifest.json` names the class:
   `"entry_point": "policy.example:ExamplePolicy"`.
2. **Upload your weights** to your own public, ungated Hugging Face model repo (safetensors
   recommended; no archives). Gated repos cannot be submitted. Upload pretrained weights even when unchanged.
   Everything `load()` reads goes in that one repo; the
   repo root is `/weights` and several models go in subfolders (`/weights/<subfolder>`,
   [your model](../contestants/SUBMIT.md#your-model)). Every judged run downloads the
   pinned commit again, so keep the repo public and the commit intact until results
   are final. To try the
   flow before you have a model, `python3 scripts/make_example_weights.py OUT_DIR`
   writes a checkpoint the example loads (standard library only; no torch needed);
   practice runs it with `--weights-dir OUT_DIR` and no `--model`.
3. **Test locally.** `python3 scripts/selftest.py --weights DIR` (your model snapshot) must end with
   `ALL PASS`: it runs your `load()` and `act()` on a real step-0 observation. `CONTRACT ONLY: …`
   means they did not run here, and says why and what to do; `FAILED: …` names the first failed check.
   Optional: run your real model on the public tasks with the practice tool
   ([PRACTICE.md](../contestants/PRACTICE.md)).
4. **Push and submit.** Push to public GitHub, then submit the repository URL,
   a branch, tag or commit, and the model link in the dashboard
   ([SUBMIT.md, Steps](../contestants/SUBMIT.md#steps)).

Never commit weights; `.gitignore` already excludes common checkpoint files.

## What is in here

| Path | What it is |
|---|---|
| `policy/example.py` | The policy you edit: a tiny linear model loaded from `/weights/model.safetensors` |
| `manifest.json` | `contract`, `schema_version` and `entry_point`. The model link you submit in the dashboard selects the model |
| `scripts/selftest.py` | Checks the manifest, your entry point and the HTTP contract; never downloads a model |
| `scripts/make_example_weights.py` | Writes the example checkpoint |
| `scripts/sample_obs/` | The six step-0 current and goal JPEGs the self-test sends to your `act()` |
| `rc_sdk/` | Serves `/healthz`, `/readyz` and `/act` around your `Policy` class. Keep it; judging uses the image's own copy |
| `examples/` | Optional alternatives, below |

## Optional

- **Serve HTTP yourself.** Set `entry_point` to a program (`"serve.py"`) that
  listens on `0.0.0.0:$RC_POLICY_PORT` and implements the contract. Copy both
  files of `examples/server_fastapi/` or `examples/server_stdlib/` to the
  repository root. The self-test starts both examples and checks them.
- **LeRobot SmolVLA.** `examples/smolvla/smolvla.py` wraps `lerobot/smolvla_base`.
  Copy it to `policy/` and set `entry_point` to
  `policy.smolvla:ExamplePolicy`.

The examples show the contract; they are not score baselines.

## Parallel track: modular policy

`policy.modular:ModularPolicy` is an offline, camera-and-proprioception baseline
for one bolt or washer going into the tray. It fits the fixture silhouette
in the side goal images, segments the moved part from current-versus-goal
views, and uses the wrist camera to refine flat-washer grasps. It plans
joint-target increments against a kinematic UR12e model and uses short
chunks near contact. Seating in bores and hex pockets is not implemented.
The kinematic model uses the public pack's UR12e joint frames, spacer,
gripper frame, and wrist-1 capsule geometry; it has no meshes or dynamics.

```sh
python3 scripts/selftest.py --manifest manifest.modular.json --weights policy/modular
python3 -m unittest discover -s tools -p test_modular.py
python3 tools/eval_modular.py --pack /path/to/reality-check-practice --seeds 0 1 2 3 4 5 6 7
```

The local evaluator needs Python 3.12, MuJoCo 4.0.1, NumPy, SciPy, Pillow,
OpenCV and PyOpenGL for EGL rendering. The evaluator renders each current
camera on access at that control step. Timing is **in-process**; it excludes
HTTP, rendering, and image encoding. The evaluator stops at the dashboard's 60-second
policy budget or 1,200 control steps. For a transport-inclusive check use
the pack's `practice run --judged --scenario-seconds 60` with the selected
manifest and actual model snapshot.

For a **modular submission**, commit a copy of `manifest.modular.json` as
`manifest.json` on a dedicated submission ref. The dashboard reads only the
root manifest. This track has no learned weights; the code holds the static
geometry and the loader requires a nonempty model snapshot. The dashboard
still requires a team-owned public, ungated Hugging Face model repository;
use a small nonempty snapshot documenting the geometric policy, and verify
it in practice before using the team's hourly submission attempt. Submit
the GitHub URL, the exact commit with the selected manifest, and the
Hugging Face model URL and revision under **Policy runs**. Only a scored run
appears on the leaderboard.
