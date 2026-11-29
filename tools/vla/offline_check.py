"""Offline load + latency check for SmolVLA as the judged image would load it.

Builds a /weights-like dir (vla/ = a lerobot SmolVLA checkpoint, vlm/ = SmolVLM2 config+processor files),
then loads with HF_HUB_OFFLINE=1 and an empty HF_HOME, and times predict_action_chunk.

  HF_HUB_OFFLINE=1 HF_HOME=$(mktemp -d) python -m tools.vla.offline_check --weights <dir> [--device cpu|mps]
"""
import argparse
import os
import time

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()
    assert os.environ.get("HF_HUB_OFFLINE") == "1", "run with HF_HUB_OFFLINE=1"
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    src, vlm = os.path.join(a.weights, "vla"), os.path.join(a.weights, "vlm")
    t0 = time.time()
    cfg = PreTrainedConfig.from_pretrained(src)
    cfg.device, cfg.vlm_model_name, cfg.load_vlm_weights = a.device, vlm, False
    pol = SmolVLAPolicy.from_pretrained(src, config=cfg).eval()
    pre, post = make_pre_post_processors(pol.config, pretrained_path=src, preprocessor_overrides={
        "device_processor": {"device": a.device}, "tokenizer_processor": {"tokenizer_name": vlm}})
    print(f"loaded offline in {time.time() - t0:.1f}s on {a.device}", flush=True)
    feats = pol.config.input_features
    frame = {"task": "Pick up the bolt and place it in the tray."}
    for k, f in feats.items():
        if k.startswith("observation.images"):
            frame[k] = torch.rand(3, 180, 320)
        else:
            frame[k] = torch.zeros(f.shape[0])
    for i in range(a.reps):
        t = time.time()
        with torch.inference_mode():
            out = post(pol.predict_action_chunk(pre(frame)))
        print(f"predict_action_chunk {tuple(out.shape)} in {time.time() - t:.2f}s", flush=True)


if __name__ == "__main__":
    main()
