"""Restyle sim frames with the Black Forest Labs API (FLUX 3 Image), keeping labels attached.

Needs BFL_API_KEY (dashboard.bfl.ai -> API -> Keys). Each image costs credits; the submit response's
`cost` is logged in index.jsonl. Start with --limit 1.

  python heldout/scripts/bfl_edit.py --credits
  python heldout/scripts/bfl_edit.py --src heldout/out/mock_a --dst heldout/synth_bfl/mock_a --limit 1
"""
import argparse
import base64
import json
import os
import random
import time
from pathlib import Path

import requests

API = "https://api.bfl.ai/v1"
STYLES = [
    "Change the room behind the table to a cluttered machine shop with tool walls and fluorescent lighting.",
    "Change the lighting to warm late-afternoon sunlight from a side window with long soft shadows.",
    "Change the table surface to brushed stainless steel and the walls to bare concrete.",
    "Change the scene to a dim factory floor lit by cool overhead LED panels.",
    "Change the room to a bright university robotics lab with whiteboards and cable trays.",
]
KEEP = ("Keep the robot arm, the fixture block with its holes and hex pockets, the tray, and every bolt, nut and "
        "washer exactly unchanged: same position, shape, size, colour and count. Do not add or remove objects on the table.")


def key():
    k = os.environ.get("BFL_API_KEY")
    if not k:
        raise SystemExit("set BFL_API_KEY")
    return {"x-key": k}


def edit(jpg: Path, prompt: str, seed: int) -> tuple[bytes, dict]:
    body = {"prompt": prompt, "images": [base64.b64encode(jpg.read_bytes()).decode()],
            "resolution": "match_input", "seed": seed}
    r = requests.post(f"{API}/flux-3-image", headers=key(), json=body, timeout=60)
    r.raise_for_status()
    sub = r.json()
    while True:
        time.sleep(1.0)
        res = requests.get(sub["polling_url"], headers=key(), timeout=60).json()
        if res["status"] == "Ready":
            return requests.get(res["result"]["sample"], timeout=60).content, {"cost": sub.get("cost"), "id": sub.get("id")}
        if res["status"] in ("Error", "Failed", "Request Moderated", "Content Moderated"):
            raise RuntimeError(f"{jpg.name}: {res}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path)
    p.add_argument("--dst", type=Path)
    p.add_argument("--views", default="left,right")
    p.add_argument("--per-image", type=int, default=1)
    p.add_argument("--limit", type=int, default=1, help="max source frames (each costs credits)")
    p.add_argument("--credits", action="store_true", help="print remaining credits and exit")
    a = p.parse_args()
    if a.credits:
        print(requests.get(f"{API}/credits", headers=key(), timeout=30).json())
        return
    a.dst.mkdir(parents=True, exist_ok=True)
    frames = sorted(f for f in a.src.glob("*.jpg") if not f.name.startswith("sheet_")
                    and f.stem.rsplit("_", 1)[1] in a.views.split(","))[: a.limit or None]
    rng = random.Random(0)
    with open(a.dst / "index.jsonl", "a") as idx:
        for f in frames:
            label = f.stem.rsplit("_", 1)[0] + ".json"
            for k, style in enumerate(rng.sample(STYLES, a.per_image)):
                seed = rng.randrange(2**31)
                img, meta = edit(f, f"{style} {KEEP}", seed)
                out = a.dst / f"{f.stem}__bfl{k}.jpg"
                out.write_bytes(img)
                row = {"image": out.name, "source": f.name, "label": label, "prompt": f"{style} {KEEP}",
                       "seed": seed, "model": "flux-3-image", **meta}
                idx.write(json.dumps(row) + "\n")
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
