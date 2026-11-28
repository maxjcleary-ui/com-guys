# Guide for coding agents

This is team com-guys' policy repository for Reality Check, a robotics hackathon. It is a copy of the
organizers' `starter/`. The policy drives a simulated UR12e arm with a Robotiq 2F-140 gripper through
fastener tasks, scored in simulation.

The rules, simulator and practice tool live in the official pack. The team clones it next to this
repo as `../reality-check-contestants`
(<https://github.com/lucasucal/reality-check-contestants>). Before changing anything, read
`../reality-check-contestants/AGENTS.md` and the files it lists, especially `docs/api.md` and the
limits table in `contestants/RULES.md`.

## Hard constraints

- Python only, using the packages in the judged image (`runtime/locks/requirements.amd64.txt` in the
  pack) plus code in this repo. Nothing is installed at judging time. Vendored pure-Python code goes under
  our own top-level package name.
- Offline. Load every model file by path from `/weights` (`RC_WEIGHTS_DIR`). Never commit weights here.
- `/scratch` is the only writable path at judging time.
- Don't edit `rc_sdk/`. Judging replaces it with the image's copy.
- 4 of 6 tasks are hidden and carry 75% of the score. Don't hard-code the public tasks.

## Check before you push

```sh
uv run --no-project --python 3.12 --with torch --with safetensors --with numpy --with fastapi --with uvicorn \
  python scripts/selftest.py --weights /path/to/snapshot   # must end with ALL PASS
```

`README.md` has the local simulator loop and the submit checklist.
