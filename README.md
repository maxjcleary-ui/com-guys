# com-guys

Our team's policy for **Reality Check** (AI Engine robotics hackathon, London, 28–29 Nov 2026).
The policy reads three cameras and drives a simulated UR12e arm through bolt and nut tasks. The top 3
teams by simulation score run their policy on the real arm.

> **Submission cutoff: Sunday 29 Nov, 12:30 London time.** One accepted submission per team per hour.
> Our best score counts, so submit early and often.

This repo is **public** (judging needs that). Other teams can read it. Weights never go here; they go
on Hugging Face.

## Who's doing what

| Person | GitHub | Working on |
|---|---|---|
| Christian | `fechachris4` | |
| | `maxjcleary-ui` (repo owner) | |
| | | |
| | | |

## Get going in 5 minutes

You need `git`, [`uv`](https://docs.astral.sh/uv/getting-started/installation/) and Python.

```sh
git clone git@github.com:maxjcleary-ui/com-guys.git
git clone https://github.com/lucasucal/reality-check-contestants.git   # the official pack: rules, simulator, practice tool
cd com-guys

# Self-test: checks the manifest, the HTTP contract and runs our load()/act(). Must end with ALL PASS.
uv run --no-project --python 3.12 --with torch --with safetensors --with numpy --with fastapi --with uvicorn \
  python scripts/selftest.py
```

Plain `python3 scripts/selftest.py` also works, but skips `load()`/`act()` if torch isn't installed.

## Try the policy in the simulator (Mac, no Docker)

Three terminals, both repos cloned side by side:

```sh
# 1. Simulator, from the pack (20–30 steps/s on a Mac)
cd reality-check-contestants/engine && uv sync && MUJOCO_GL=cgl .venv/bin/python -m rc_engine

# 2. Our policy as a server on :8080 (example weights; swap in a real snapshot dir)
cd com-guys
python3 scripts/make_example_weights.py /tmp/example-weights
RC_WEIGHTS_DIR=/tmp/example-weights PYTHONPATH=rc_sdk \
  uv run --no-project --python 3.12 --with torch --with safetensors --with numpy python -m rc_sdk

# 3. Play the public tasks (--max-steps 240 for a quick run, --room real_cell to rehearse the final room)
cd reality-check-contestants/runner && uv run python -m rc_runner.practice \
  --engine http://127.0.0.1:8090 --policy http://127.0.0.1:8080 \
  --tasks bolt_to_tray,bolt_and_nut_to_fixture --seeds 0-3 --judged
```

This skips the judged image. Before a real submission, run the pack's `practice run` in Docker
([PRACTICE.md](https://github.com/lucasucal/reality-check-contestants/blob/main/contestants/PRACTICE.md)),
which uses the same image, mounts and checks as judging.

## The rules that shape our choices

- **6 tasks: 2 public, 4 hidden. The hidden ones are 75% of the score.** They use the same parts and the
  same kind of instructions. Hard-coding the public tasks caps us at about a quarter of the points, so the
  policy has to read the instruction and the cameras.
- **Finishing beats everything.** A completed task scores 70–105 points; an unfinished one scores under 15.
  Precision and speed only add points on top of a finish.
- **Each attempt:** 60 simulated seconds (1,200 steps at 20 Hz) and 90 s of total `/act` time.
  Joint steps are clamped to ±0.05 rad per step.
- **Inputs:** the instruction, current and goal JPEGs from the `wrist`, `left` and `right` cameras
  (640×360), and joint positions. **Output:** 6 joint deltas plus a gripper value (0 closed, 1 open),
  or a chunk of up to 16.
- **Judging is offline, on an RTX PRO 6000.** Only the image's packages plus our own Python code.
  Nothing from `requirements.txt` gets installed. Every model file is loaded from `/weights`.

Full detail: [RULES.md](https://github.com/lucasucal/reality-check-contestants/blob/main/contestants/RULES.md) ·
[policy API](https://github.com/lucasucal/reality-check-contestants/blob/main/docs/api.md) ·
[what's in the image](https://github.com/lucasucal/reality-check-contestants/blob/main/contestants/KNOWN-ISSUES.md)

## What's in this repo

| Path | What it is |
|---|---|
| `manifest.json` | Names the policy class judging loads (`policy.example:ExamplePolicy`) |
| `policy/example.py` | **The file we edit.** `load()` reads the model from `/weights`, `act(obs)` returns the action |
| `examples/smolvla/` | A ready SmolVLA (LeRobot) policy for this API. Copy it to `policy/` to use it |
| `examples/server_*` | Run your own HTTP server instead of the class, if we need to |
| `scripts/selftest.py` | The pre-push check. Must end with `ALL PASS` |
| `scripts/sample_obs/` | One real observation the self-test feeds to `act()` |
| `rc_sdk/` | The organizers' SDK. Don't edit it: judging uses the image's own copy |
| `AGENTS.md` | Brief for coding agents (Claude Code, Codex, Cursor) |
| `docs/STARTER.md` | The organizers' original starter guide |

## How we work

1. **Branch per person** (`christian/smolvla`, `max/data`). Merge to `main` only when the self-test passes.
2. **`main` is what we submit.** Keep it working.
3. **Never commit weights** (`.gitignore` blocks the common formats). Model files go to our one public,
   ungated Hugging Face repo, every model in its own subfolder.
4. **Before each submission:** self-test passes on the exact Hugging Face revision, then `practice run`.

## Submit checklist

- [ ] Everyone on the EngineExchange team is approved and checked in
- [ ] Weights uploaded to our public, ungated Hugging Face repo: `hf upload <org>/<model> OUT_DIR .`
- [ ] `hf download <org>/<model> --revision <rev> --local-dir /tmp/snapshot`, then
      `python3 scripts/selftest.py --weights /tmp/snapshot` ends with `ALL PASS`
- [ ] `main` pushed; note the commit SHA
- [ ] EngineExchange → **Policy runs** → repo URL + commit SHA, model link + revision

Don't delete or force-push the Hugging Face repo until results are final: every judged run downloads
the pinned commit again.

## Links

- Official pack (rules, simulator, practice tool): <https://github.com/lucasucal/reality-check-contestants>
- Real-arm demonstration data, 93 episodes: <https://huggingface.co/datasets/w3joe/reality-check-dataset>
- SmolVLA base model: <https://huggingface.co/lerobot/smolvla_base>
- Team, submissions, cutoff, leaderboard: <https://www.aiengine.exchange/>
- Questions and bugs for the organizers: <https://github.com/lucasucal/reality-check-contestants/issues>
