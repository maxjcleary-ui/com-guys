"""Score the modular policy's perception (perceive) against ground truth, without moving the arm.

Saves the left/right frames so they can be FLUX-restyled and re-scored (--images <dir from flux_modal.py>).
From the contestants repo's engine/ dir:
  MUJOCO_GL=egl PYTHONPATH=. .venv/bin/python perception_check.py --repo <com-guys-modular> \
      --packs <pack> --profile eval --seeds 0-19 --out <dir> [--images <flux out dir>]
"""
import argparse, base64, io, json, os, sys
from pathlib import Path

import numpy as np
from PIL import Image


def b64(img):
    buf = io.BytesIO()
    img.convert("RGB").resize((640, 360)).save(buf, "JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--packs", type=Path, nargs="*", default=[])
    p.add_argument("--tasks", default="bolt_to_tray")
    p.add_argument("--profile", default="public")
    p.add_argument("--seeds", default="0-19")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--images", type=Path, help="FLUX output dir: score <frame>__v<k>.jpg instead of the sim frame")
    a = p.parse_args()
    sys.path[:0] = [str(a.repo), str(a.repo / "rc_sdk")]
    from rc_engine.packs import load_packs
    from rc_engine.schema import _jpeg_b64
    from rc_engine.tasks import builtin_catalog
    from policy.modular.vision import perceive

    lo, _, hi = a.seeds.partition("-")
    seeds = range(int(lo), int(hi or lo) + 1)
    cat = builtin_catalog()
    for pack in a.packs:
        load_packs(pack, cat)
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for task in a.tasks.split(","):
        env = cat.make(task)
        env.configure_episode("three_view", 1200)
        env.render = False
        for seed in seeds:
            env.reset(seed, {"profile": a.profile})
            m, d = env.model, env.data
            kind = next(k for k in ("bolt", "washer", "nut") if k in env.spec.sentence().lower())
            parts = {m.body(b).name: d.xpos[b].copy() for b in range(1, m.nbody) if m.body(b).name.startswith("part_")}
            stem = f"{task}_{a.profile}_s{seed}"
            sim = {}
            for c in env.spec.cameras:
                arr = env._grab(d, c.name, (c.width, c.height))
                Image.fromarray(arr).save(a.out / f"{stem}_{c.name}.jpg", quality=92)
                sim[c.name] = _jpeg_b64(arr, 90)
            variants = [("sim", sim)]
            if a.images:
                for k in range(8):
                    lp, rp = a.images / f"{stem}_left__v{k}.jpg", a.images / f"{stem}_right__v{k}.jpg"
                    if lp.exists() and rp.exists():
                        variants.append((f"flux_v{k}", {**sim, "left": b64(Image.open(lp)), "right": b64(Image.open(rp))}))
            goal = env.spec.episode_goal.jpeg(90)
            for name, imgs in variants:
                try:
                    s = perceive(imgs, goal, kind)
                except Exception as e:
                    s, err = None, str(e)
                if s is None:
                    row = {"found": False, "err_mm": None}
                else:
                    err = min(np.linalg.norm(s.part.center[:2] - v[:2]) for v in parts.values()) * 1000
                    row = {"found": True, "err_mm": round(float(err), 1)}
                row.update(task=task, seed=seed, profile=a.profile, kind=kind, variant=name,
                           room=getattr(getattr(env, "episode", None), "room", None))
                rows.append(row)
                print(json.dumps(row), flush=True)
        env.close()
    (a.out / ("perception_flux.jsonl" if a.images else "perception.jsonl")).write_text("\n".join(map(json.dumps, rows)) + "\n")


if __name__ == "__main__":
    main()
