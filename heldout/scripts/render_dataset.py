"""Load a pack into the engine, reset every task x seed with the eval profile, save views + ground truth."""
import json, sys, time
from pathlib import Path
import mujoco
from PIL import Image
from rc_engine.packs import load_packs
from rc_engine.tasks import builtin_catalog

pack, out, seeds = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 4
profile = sys.argv[4] if len(sys.argv) > 4 else "eval"
out.mkdir(parents=True, exist_ok=True)
cat = builtin_catalog()
ids = load_packs(pack, cat)
tasks = ids + (sys.argv[5].split(",") if len(sys.argv) > 5 else [])
print("loaded", ids, flush=True)
for tid in tasks:
    t = time.time()
    env = cat.make(tid)
    for seed in range(seeds):
        obs = env.reset(seed, {"profile": profile})
        sheet = Image.new("RGB", (640 * 3, 360))
        for i, k in enumerate(("left", "right", "wrist")):
            Image.fromarray(obs.images[k]).save(out / f"{tid}_s{seed}_{k}.jpg", quality=92)
            sheet.paste(Image.fromarray(obs.images[k]), (640 * i, 0))
        sheet.save(out / f"sheet_{tid}_s{seed}.jpg", quality=85)
        m, d = env.model, env.data
        gt = {"task": tid, "seed": seed, "profile": profile, "instruction": env.episode.instruction,
              "room": getattr(getattr(env, "episode", None), "room", None), "bodies": {}}
        for b in range(1, m.nbody):
            name = m.body(b).name
            if name.startswith("part_") or name.startswith("clutter") or name == "fixture":
                gt["bodies"][name] = {"pos": d.xpos[b].round(5).tolist(), "quat_wxyz": d.xquat[b].round(5).tolist(), "on_table": bool(d.xpos[b][2] > -0.05)}
        gt["parts"] = {tp.name: tp.part.part_id for tp in getattr(env, "_parts", {}).values()} if isinstance(getattr(env, "_parts", None), dict) else None
        (out / f"{tid}_s{seed}.json").write_text(json.dumps(gt))
    print(f"{tid}: {seeds} seeds ok ({time.time() - t:.1f}s)", flush=True)
