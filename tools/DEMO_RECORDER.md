# Reality Check demo recorder

This development tool uses the engine's true poses to build **lying M30 bolt → tray**
demonstrations. It does not change the submitted policy, run on real hardware, or teach a
policy to find a part from pixels.

## Record

1. Clone [the contestant pack](https://github.com/lucasucal/reality-check-contestants)
   alongside this repo. Use Python 3.11+ and the pack's MuJoCo, NumPy, and Pillow versions
   (e.g. `uv sync --project ../reality-check-contestants/engine --no-dev`).
2. Run from this repo's root using that environment:

   ```sh
   ../reality-check-contestants/engine/.venv/bin/python -m tools.record_demo \
     --pack ../reality-check-contestants --seeds 2 4 12 --library demo_library.json
   ```

   The default endpoint is the team's [Modal engine](https://maxjcleary--rc-engine-engine.us-east.modal.run/readyz).
   Its bare URL has no page. Override the endpoint with `--engine-url http://127.0.0.1:8090` for a local engine.
   The engine supports **one active episode**: coordinate before running against the same endpoint.
   Odd seeds select the washer variant; some even seeds start with a leaning or standing bolt.
   The recorder reports these as skipped. It saves only engine-confirmed successes and replaces
   the entry for a task/seed when it is recorded again.

Each `schema_version: 1` entry identifies the part, seat, start state and seed. The ordered
waypoints specify a `gripperframe` pose (`position_m`, `quaternion_wxyz`) relative to
`part` (bolt's initial MuJoCo body frame) or `seat` (tray centre at the floor, axes aligned
with the fixture). Compose the live frame with the recorded relative pose before IK.
Gripper is absolute (1 open, 0 closed); settle times are in 20 Hz simulator steps.
The motion adapter implements `plan(q, position, rotation, gripper, *, max_delta, settle_steps)`
and yields engine action chunks. `q` is the last **commanded** joint position, not the
lagging measurement; pose arguments are in simulator world coordinates (not arm base).
Direct reset/step responses expose `simulator_state` for this tool; judged and practice
policies receive the nested observation, not that snapshot.

## Watch

Add `--video-dir ../episode-videos` to record tiled MP4s; install FFmpeg with `libx264`.
Use `--frame-stride 1` for full 20 Hz video or the default 4 to reduce rendering traffic.
The main engine provides the three policy cameras. The debug engine adds booth, side and
orbit spectator views. To watch locally (requires FastAPI and Uvicorn):

```sh
python -m tools.episode_viewer --video-dir ../episode-videos
# Open http://127.0.0.1:8091/
```

To share a browser link across laptops, a teammate with credentials for the team's Modal
workspace can deploy:

```sh
modal deploy tools/modal_engine.py::debug_app
modal deploy tools/modal_viewer.py
```

Share the **viewer** URL printed by the second command. Start recording with
`--engine-url <debug-engine-url> --video-dir ../episode-videos --publish-viewer`
from a shell authenticated to that workspace. The viewer is read-only and **anyone with the
URL can see frames and recordings**; only an authenticated Modal client can publish. The page
auto-refreshes its latest frame and lists completed videos from the `rc-episode-videos` Volume.
Other episode runners can use `tools.episode_video.EpisodeVideo` as a context manager and call it
with each raw engine reset/step response to record or publish their runs too.

## Checks

```sh
PYTHONPATH=../reality-check-contestants/engine ../reality-check-contestants/engine/.venv/bin/python \
  -m unittest discover -s scripts -p 'test_demo_recorder.py'
```

This exercises object-frame transforms, action bounds, skip cases and actual local MuJoCo scoring
without rendering or using the hosted GPU.
