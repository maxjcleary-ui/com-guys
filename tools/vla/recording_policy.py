"""Demo recorder: the scripted ModularPolicy, plus a log of what it saw and did.

Data collection only, never submitted. Served by rc_sdk like any policy and driven by the
organizers' runner (`rc_runner.practice --judged --journal-dir ...`), so the episodes, seeds and
outcomes are exactly the harness's. The runner journal gives seed + outcome per episode_id; this
recorder gives the pixels and proprio, which practice journals do not keep.

Per episode it writes  $RC_REC_DIR/<episode_id>/steps.jsonl  and  <step>_<view>.jpg  (320x180).

Env:
  RC_REC_DIR    output root (default /private/tmp/claude-501/vla-data/raw)
  RC_REC_CHUNK  cap on actions per /act (default 2): smaller = an observation more often.
                The scripted plan is unchanged; only how many queued actions go out per call.

Serve:  PYTHONPATH=$R:$R/rc_sdk RC_WEIGHTS_DIR=$R/policy/modular python -m rc_sdk \
          --port 8084 --policy tools.vla.recording_policy:RecordingPolicy
"""

from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path

from PIL import Image

from policy.modular import ModularPolicy

VIEWS = ("wrist", "left", "right")
SIZE = (320, 180)
CAP = max(1, int(os.environ.get("RC_REC_CHUNK", "2")))


def _small_jpeg(b64: str) -> bytes:
    with Image.open(io.BytesIO(base64.b64decode(b64))) as im:
        im = im.convert("RGB").resize(SIZE, Image.BILINEAR)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=88)
        return buf.getvalue()


class RecordingPolicy(ModularPolicy):
    # ModularPolicy sets self.limit in several places; cap it without touching its code.
    @property
    def limit(self):
        return min(getattr(self, "_limit_raw", 12), CAP)

    @limit.setter
    def limit(self, value):
        self._limit_raw = value

    def load(self):
        super().load()
        self.rec_root = Path(os.environ.get("RC_REC_DIR", "/private/tmp/claude-501/vla-data/raw"))
        self.rec_root.mkdir(parents=True, exist_ok=True)
        self._seen: set[tuple[str, int]] = set()

    def act(self, observation):
        out = super().act(observation)
        key = (str(observation.get("episode_id")), int(observation.get("step", -1)))
        if key in self._seen:
            return out
        self._seen.add(key)
        try:
            self._record(observation, out)
        except Exception as exc:  # recording must never break the rollout
            print(f"[recorder] {exc!r}", flush=True)
        return out

    def _record(self, obs, out):
        ep_dir = self.rec_root / str(obs["episode_id"])
        ep_dir.mkdir(parents=True, exist_ok=True)
        step = int(obs["step"])
        for view in VIEWS:
            (ep_dir / f"{step:04d}_{view}.jpg").write_bytes(_small_jpeg(obs["images"][view]))
        if step == 0:
            for view in VIEWS:
                goal = (obs.get("goal") or {}).get(view)
                if goal:
                    (ep_dir / f"goal_{view}.jpg").write_bytes(_small_jpeg(goal))
        row = {
            "step": step,
            "task_id": obs.get("task_id"),
            "instruction": obs.get("instruction"),
            "proprio": obs.get("proprio"),
            "action": out,
            "stage": getattr(self, "stage", None),
            "attempts": getattr(self, "attempts", None),
            "kind": getattr(self, "kind", None),
        }
        with (ep_dir / "steps.jsonl").open("a") as fh:
            fh.write(json.dumps(row, separators=(",", ":"), default=float) + "\n")
