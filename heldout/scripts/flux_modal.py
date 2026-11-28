"""FLUX.2 [klein] 4B (Apache-2.0, ungated) image editing on a Modal GPU: restyle sim frames, keep geometry.

modal run flux_modal.py --src out/mock_a --dst synth/mock_a [--per-image 3] [--limit 0]
Writes <dst>/<frame>__v<k>.jpg plus <dst>/index.jsonl (source frame, prompt, seed, label file).
"""
import io
import json
import random
from pathlib import Path

import modal

MODEL = "black-forest-labs/FLUX.2-klein-4B"
app = modal.App("rc-flux-synth")
cache = modal.Volume.from_name("rc-flux-cache", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.11")
         .apt_install("git")
         .pip_install("torch==2.6.0", "transformers>=4.51", "accelerate", "safetensors", "sentencepiece", "pillow",
                      "huggingface_hub[hf_transfer]", "git+https://github.com/huggingface/diffusers.git")
         .env({"HF_HOME": "/cache", "HF_HUB_ENABLE_HF_TRANSFER": "1"}))

KEEP = ("Keep the robot arm, the grey fixture block, the table, and every metal bolt, nut and washer exactly where "
        "they are, with the same shape, size and count. Do not add or remove any objects on the table.")
STYLES = [
    "Change the background to a busy machine shop with brick walls and shelves of tools.",
    "Make the lighting warm late-afternoon sunlight from a window, with long soft shadows.",
    "Make it look like a dim factory floor lit by cold fluorescent tube lights.",
    "Change the background to a cluttered university robotics lab with whiteboards and monitors.",
    "Make the table surface brushed stainless steel and the walls painted dark blue.",
    "Make the photo look like a real camera image: slight sensor noise, mild motion blur and lens vignetting.",
    "Change the background to an outdoor loading dock with daylight and concrete walls.",
    "Make the lighting harsh and overhead with strong specular highlights on the metal.",
]


@app.cls(image=image, gpu="L40S", volumes={"/cache": cache}, timeout=1800, scaledown_window=120)
class Klein:
    @modal.enter()
    def load(self):
        import torch
        from diffusers import Flux2KleinPipeline
        self.pipe = Flux2KleinPipeline.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to("cuda")
        cache.commit()

    @modal.method()
    def edit(self, jpg: bytes, prompt: str, seed: int) -> bytes:
        import torch
        from PIL import Image
        src = Image.open(io.BytesIO(jpg)).convert("RGB")
        w, h = src.size
        out = self.pipe(image=[src.resize((1024, 576))], prompt=prompt, height=576, width=1024,
                        num_inference_steps=4, guidance_scale=1.0,
                        generator=torch.Generator("cuda").manual_seed(seed)).images[0]
        buf = io.BytesIO()
        out.resize((w, h), Image.LANCZOS).save(buf, "JPEG", quality=92)
        return buf.getvalue()


@app.local_entrypoint()
def main(src: str, dst: str, per_image: int = 3, limit: int = 0, views: str = "left,right"):
    src_dir, dst_dir = Path(src), Path(dst)
    dst_dir.mkdir(parents=True, exist_ok=True)
    frames = sorted(p for p in src_dir.glob("*.jpg") if not p.name.startswith("sheet_") and p.stem.rsplit("_", 1)[1] in views.split(","))
    if limit:
        frames = frames[:limit]
    rng = random.Random(0)
    jobs = []
    for f in frames:
        for k, style in enumerate(rng.sample(STYLES, per_image)):
            jobs.append((f, k, f"{style} {KEEP}", rng.randrange(2**31)))
    klein = Klein()
    results = klein.edit.starmap([(f.read_bytes(), p, s) for f, _, p, s in jobs])
    with open(dst_dir / "index.jsonl", "a") as idx:
        for (f, k, prompt, seed), jpg in zip(jobs, results):
            name = f"{f.stem}__v{k}.jpg"
            (dst_dir / name).write_bytes(jpg)
            label = f.stem.rsplit("_", 1)[0] + ".json"
            idx.write(json.dumps({"image": name, "source": f.name, "view": f.stem.rsplit("_", 1)[1], "label": label,
                                  "prompt": prompt, "seed": seed, "model": MODEL}) + "\n")
    print(f"wrote {len(jobs)} images to {dst_dir}")
