"""Generate reflective-failure frames, run FindCheckSegmenter on them, and write
inspectable evidence: overlay PNGs (green=accepted, red=rejected) + metrics.json.

Usage: python3 scripts/segmentation_evidence.py [--out evidence/segmentation]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from policy.segmentation import FindCheckSegmenter, StubBackend  # noqa: E402


def frame(seed: int, blobs: list[tuple[int, int, int, int, int]]) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = rng.integers(20, 50, (128, 128, 3), dtype=np.uint8)
    for x0, y0, x1, y1, v in blobs:
        img[y0:y1, x0:x1] = v
    return img


def draw_overlay(img: np.ndarray, res, view: str, title: str) -> Image.Image:
    im = Image.fromarray(img).resize((384, 384), Image.NEAREST)
    d = ImageDraw.Draw(im)
    for c in res.accepted:
        if c.view != view:
            continue
        x0, y0, x1, y1 = [v * 3 for v in c.bbox]
        d.rectangle([x0, y0, x1, y1], outline=(0, 255, 0), width=3)
        d.text((x0, y0 - 12), "ACCEPT", fill=(0, 255, 0))
    for c, reason in res.rejected:
        if c.view != view:
            continue
        x0, y0, x1, y1 = [v * 3 for v in c.bbox]
        d.rectangle([x0, y0, x1, y1], outline=(255, 0, 0), width=3)
        d.text((x0, y0 - 12), "REJECT", fill=(255, 0, 0))
    d.text((4, 4), title, fill=(255, 255, 0))
    return im


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="evidence/segmentation")
    out_dir = Path(ap.parse_args().out)
    out_dir.mkdir(parents=True, exist_ok=True)

    scenes = {
        "reflective_failure": {
            # bolt present in both side views; specular blob only in left
            "left": frame(2, [(60, 40, 76, 56, 220), (10, 100, 26, 116, 230)]),
            "right": frame(3, [(74, 42, 90, 58, 220)]),
        },
        "clean": {
            "left": frame(4, [(60, 40, 76, 56, 220)]),
            "right": frame(5, [(74, 42, 90, 58, 220)]),
        },
    }

    seg = FindCheckSegmenter(StubBackend())
    metrics = {"backend": "stub", "scenes": {}}
    for name, imgs in scenes.items():
        for stage in ("find", "check"):
            t0 = time.perf_counter()
            res = getattr(seg, stage)(imgs)
            dt_ms = (time.perf_counter() - t0) * 1000
            metrics["scenes"].setdefault(name, {})[stage] = {
                "accepted": len(res.accepted),
                "rejected": len(res.rejected),
                "reject_reasons": [r for _, r in res.rejected],
                "ms": round(dt_ms, 2),
            }
            for view, img in imgs.items():
                draw_overlay(img, res, view, f"{name}/{stage}/{view}").save(
                    out_dir / f"{name}_{stage}_{view}_overlay.png")
            Image.fromarray(imgs["left"]).save(out_dir / f"{name}_left_raw.png")
            Image.fromarray(imgs["right"]).save(out_dir / f"{name}_right_raw.png")

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    print(f"evidence -> {out_dir}")


if __name__ == "__main__":
    main()
