"""Fine-tuned SmolVLA behind the Policy class (exp/vla).

Weights layout in the model repo (mounted read-only at /weights, RC_WEIGHTS_DIR):
  /weights/vla/   lerobot checkpoint: config.json, model.safetensors, policy_pre/postprocessor*.json
  /weights/vlm/   SmolVLM2-500M-Video-Instruct config, processor and tokenizer files (no weights needed;
                  SmolVLA reads AutoConfig/AutoProcessor from here instead of the hub, so it loads offline)

Matches the training data built by tools/vla/build_dataset.py:
  - cameras downscaled to 320x180 with the recorder's exact PIL bilinear + JPEG q88 round trip
  - state = 6 joint_pos + gripper opening
  - each model action = joint delta over 2 sim steps (6) + gripper target (1); sent as 2 sim steps of delta/2
  - returns an action_chunk of N_FRAMES model actions (2*N_FRAMES sim steps)
Every commanded step goes through the scripted policy's joint/box limits (policy.modular.motion);
a step that would leave them is replaced by a hold.
"""

from __future__ import annotations

import base64
import io
import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from rc_sdk.policy import Policy

from .modular.motion import HOME_Q, Motion

VIEWS = ("wrist", "left", "right")
CAMS = ("observation.images.camera1", "observation.images.camera2", "observation.images.camera3")
SIZE = (320, 180)
FRAME_STEPS = 2
N_FRAMES = int(os.environ.get("RC_VLA_FRAMES", "8"))  # 8 frames = 16 sim steps per /act
STEP_CAP = 0.028  # rad per sim step, same as the scripted line() moves


def small_frame(b64: str) -> np.ndarray:
    """Exactly the recorder's downscale (tools/vla/recording_policy.py), decoded back to RGB."""
    with Image.open(io.BytesIO(base64.b64decode(b64))) as im:
        im = im.convert("RGB").resize(SIZE, Image.BILINEAR)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=88)
    with Image.open(io.BytesIO(buf.getvalue())) as im2:
        return np.asarray(im2.convert("RGB"))


class VLAPolicy(Policy):
    def load(self) -> None:
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        weights = Path(os.environ.get("RC_WEIGHTS_DIR", "/weights"))
        source, vlm = weights / "vla", weights / "vlm"
        if not (source / "config.json").exists() or not (vlm / "config.json").exists():
            raise RuntimeError(f"expected {source}/config.json and {vlm}/config.json in the model snapshot")
        self.torch = torch
        device = "cuda" if torch.cuda.is_available() else os.environ.get("RC_VLA_DEVICE", "cpu")
        config = PreTrainedConfig.from_pretrained(str(source))
        config.device = device
        config.vlm_model_name = str(vlm)  # offline: never the hub id
        config.load_vlm_weights = False  # the backbone weights come from vla/model.safetensors
        config.n_action_steps = N_FRAMES
        self.policy = SmolVLAPolicy.from_pretrained(str(source), config=config)
        self.policy.eval()
        self.pre, self.post = make_pre_post_processors(
            self.policy.config, pretrained_path=str(source),
            preprocessor_overrides={"device_processor": {"device": device},
                                    "tokenizer_processor": {"tokenizer_name": str(vlm)}})
        self.motion = Motion()
        self.episode = None

    def _reset(self, episode_id, joint_pos):
        self.episode = episode_id
        self.commanded = np.array(joint_pos, dtype=float)
        self.policy.reset()
        self.cache: dict[int, dict] = {}

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        torch = self.torch
        episode_id, step = obs["episode_id"], int(obs["step"])
        if episode_id != self.episode or step == 0:
            self._reset(episode_id, obs["proprio"]["joint_pos"])
        if step in self.cache:
            return self.cache[step]
        prop = obs["proprio"]
        frame = {"observation.state": torch.tensor(list(prop["joint_pos"]) + [prop["gripper"]], dtype=torch.float32),
                 "task": obs["instruction"]}
        for cam, view in zip(CAMS, VIEWS):
            frame[cam] = torch.from_numpy(small_frame(obs["images"][view]).transpose(2, 0, 1).copy()).float() / 255.0
        batch = self.pre(frame)
        with torch.inference_mode():
            chunk = self.policy.predict_action_chunk(batch)
            chunk = self.post(chunk)
        chunk = chunk.detach().float().cpu().numpy().reshape(-1, chunk.shape[-1])[:N_FRAMES]
        actions = []
        for row in chunk:
            d = np.clip(row[:6] / FRAME_STEPS, -STEP_CAP, STEP_CAP)
            g = float(np.clip(row[6], 0.0, 1.0)) if row.shape[0] > 6 else 1.0
            for _ in range(FRAME_STEPS):
                nxt = self.commanded + d
                if not np.isfinite(nxt).all() or not self.motion.clear(nxt):
                    step_d = np.zeros(6)
                else:
                    step_d = d
                    self.commanded = nxt
                actions.append({"type": "joint_delta", "values": [float(v) for v in step_d], "gripper": g})
        out = {"type": "action_chunk", "actions": actions}
        self.cache[step] = out
        return out
