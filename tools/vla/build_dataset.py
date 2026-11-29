"""Turn recorded scripted-policy rollouts into a LeRobot dataset (train / val split by seed).

Inputs (both outside git):
  raw/<episode_id>/       recorder output (tools/vla/recording_policy.py): 320x180 JPEGs + steps.jsonl
  journals/<batch>/       organizers' runner journals: episode_id -> task, seed, outcome

Frame layout (10 Hz, one frame per 2 simulator steps):
  observation.images.camera1/2/3   wrist / left / right, 180x320 RGB (same slot order as the
                                   starter's SmolVLA example)
  observation.state                6 joint_pos + gripper opening (7)
  action                           summed joint_delta over the frame's 2 sim steps (6) + gripper target (1)
  task                             instruction text

Splits (PLAN.md): only seeds >= 1000 are read; seeds 0-7, 100-107 and the videos are refused.
  val   = seed % 10 == 9 (original pool wording kept)
  train = the rest, every episode relabelled with a training phrasing that is never a held-out one
          (the behaviour depends on the wording only through the part named, so the relabel is exact).
  New-wording check: evaluate val frames with the held-out phrasings swapped in (HELD_OUT_TEMPLATES).
Kept: successful episodes. Success after a retry (attempts > 1) is kept and tagged "recovery".
Failures are listed in the manifest only.

  python -m tools.vla.build_dataset --data /private/tmp/claude-501/vla-data --out <dir> [--limit N]
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

VIEWS = ("wrist", "left", "right")
CAMS = ("observation.images.camera1", "observation.images.camera2", "observation.images.camera3")
FRAME_STEPS = 2
FPS = 20 // FRAME_STEPS
H, W = 180, 320

# Held out of training to test new wording (both public pools contain them).
HELD_OUT = re.compile(r"^(carry the \w+ over to the tray|set the \w+ down in the tray)\.?$", re.I)
HELD_OUT_TEMPLATES = ["Carry the {p} over to the tray.", "Set the {p} down in the tray."]
# Our own phrasings, not in the public pool: train-time wording variety.
PARAPHRASES = {
    "tray": [
        "Pick up the {p} and place it in the tray.", "Put the {p} in the tray.", "Drop the {p} into the tray.",
        "Move the {p} to the tray.", "Place the {p} in the tray.", "Pick up the {p} and put it in the tray.",
        "Grab the {p} and drop it in the tray.", "Transfer the {p} into the tray.",
        "Lift the {p} and leave it in the tray.", "The {p} goes in the tray.",
        "Get the {p} into the tray.", "Take the {p} and put it into the tray.",
    ],
}
PART = re.compile(r"\b(bolt|washer|nut)\b", re.I)
FORBIDDEN_SEEDS = set(range(0, 8)) | set(range(100, 108))


def load_journals(root: Path) -> dict[str, dict]:
    """episode_id -> {task_id, seed, outcome, steps, batch}."""
    out = {}
    for path in sorted(root.glob("*/episode-*.jsonl")):
        info: dict = {"batch": path.parent.name}
        eid = None
        with path.open() as fh:
            for line in fh:
                rec = json.loads(line)
                kind = rec.get("type")
                if kind == "episode_start":
                    info.update(task_id=rec.get("task_id"), seed=rec.get("seed"))
                elif kind == "reset":
                    eid = rec["response"].get("episode_id")
                elif kind == "step" and eid is None:
                    eid = rec.get("episode_id")
                elif kind == "episode_end":
                    info.update(outcome=rec.get("outcome"), steps=rec.get("steps"))
        if eid:
            out[eid] = info
    return out


def action_stream(rows: list[dict]) -> list[dict]:
    """Concatenate the per-step joint_delta actions the policy returned, in step order."""
    stream: list[dict] = []
    for row in rows:
        act = row["action"]
        acts = act["actions"] if act.get("type") == "action_chunk" else [act]
        start = row["step"]
        if start < len(stream):
            stream = stream[:start]
        while len(stream) < start:  # should not happen; pad with a hold
            stream.append({"values": [0.0] * 6, "gripper": stream[-1]["gripper"] if stream else 1.0})
        stream.extend(acts)
    return stream


def train_phrasing(instruction: str, rng: random.Random) -> str:
    m = PART.search(instruction)
    if "tray" in instruction.lower() and m:
        return rng.choice(PARAPHRASES["tray"]).format(p=m.group(1).lower())
    return instruction  # fixture task: keep the pool phrasing


def episode_frames(ep_dir: Path, last_step: int):
    rows = [json.loads(l) for l in (ep_dir / "steps.jsonl").read_text().splitlines() if l.strip()]
    rows.sort(key=lambda r: r["step"])
    stream = action_stream(rows)
    obs_steps = [r["step"] for r in rows]
    by_step = {r["step"]: r for r in rows}
    end = min(len(stream), last_step) // FRAME_STEPS * FRAME_STEPS
    frames, stale = [], 0
    j = 0
    for s in range(0, end, FRAME_STEPS):
        while j + 1 < len(obs_steps) and obs_steps[j + 1] <= s:
            j += 1
        obs_step = obs_steps[j]
        stale += obs_step != s
        row = by_step[obs_step]
        pair = stream[s:s + FRAME_STEPS]
        delta = np.sum([a["values"] for a in pair], axis=0)
        frames.append({
            "obs_step": obs_step,
            "state": np.array(list(row["proprio"]["joint_pos"]) + [row["proprio"]["gripper"]], np.float32),
            "action": np.array(list(delta) + [pair[-1]["gripper"]], np.float32),
        })
    meta = {
        "instruction": rows[0]["instruction"],
        "task_id": rows[0]["task_id"],
        "max_attempts": max((r.get("attempts") or 0) for r in rows),
        "stale_frames": stale,
    }
    return frames, meta


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("/private/tmp/claude-501/vla-data"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0, help="max episodes per split (dry runs)")
    ap.add_argument("--videos", action="store_true", help="store cameras as video (smaller) instead of PNG")
    args = ap.parse_args(argv)

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    journals = load_journals(args.data / "journals")
    rng = random.Random(0)
    features = {cam: {"dtype": "video" if args.videos else "image", "shape": (H, W, 3),
                      "names": ["height", "width", "channels"]} for cam in CAMS}
    features["observation.state"] = {"dtype": "float32", "shape": (7,),
                                     "names": ["j0", "j1", "j2", "j3", "j4", "j5", "gripper"]}
    features["action"] = {"dtype": "float32", "shape": (7,),
                          "names": ["d0", "d1", "d2", "d3", "d4", "d5", "gripper"]}

    # Same (task, seed) recorded twice (e.g. 075cfdd then modular-v2): keep one, preferring v2_ batches.
    best: dict = {}
    for eid, info in journals.items():
        key = (info.get("task_id"), info.get("seed"))
        rank = (info.get("outcome") == "success", info.get("batch", "").startswith("v2_"))
        if key not in best or rank > best[key][0]:
            best[key] = (rank, eid)
    keep = {eid for _, eid in best.values()}
    journals = {eid: info for eid, info in journals.items() if eid in keep}
    manifest = {"episodes": [], "counts": {}}
    plan: dict[str, list] = {"train": [], "val": []}
    for eid, info in sorted(journals.items(), key=lambda kv: (kv[1].get("task_id") or "", kv[1].get("seed") or 0)):
        ep_dir = args.data / "raw" / eid
        seed = info.get("seed")
        entry = {"episode_id": eid, **info}
        if seed is None or seed < 1000 or seed in FORBIDDEN_SEEDS:
            entry["use"] = "refused: not a train seed"
        elif not (ep_dir / "steps.jsonl").exists():
            entry["use"] = "no recording"
        elif info.get("outcome") != "success":
            entry["use"] = "failure (not trained on)"
        else:
            frames, meta = episode_frames(ep_dir, info.get("steps") or 10**9)
            held = bool(HELD_OUT.match(meta["instruction"].strip()))
            split = "val" if seed % 10 == 9 else "train"
            task = meta["instruction"] if split == "val" else train_phrasing(meta["instruction"], rng)
            entry.update(meta, use=split, held_out_wording=held, train_task=task, frames=len(frames),
                         tag="recovery" if meta["max_attempts"] > 1 else "clean")
            plan[split].append((ep_dir, frames, task))
        manifest["episodes"].append(entry)

    for split, items in plan.items():
        if args.limit:
            items = items[:args.limit]
        root = args.out / split
        ds = LeRobotDataset.create(repo_id=f"local/rc-scripted-{split}", fps=FPS, features=features,
                                   root=root, robot_type="ur12e_robotiq2f140", use_videos=args.videos)
        for ep_dir, frames, task in items:
            for fr in frames:
                frame = {"observation.state": fr["state"], "action": fr["action"], "task": task}
                for cam, view in zip(CAMS, VIEWS):
                    with Image.open(ep_dir / f"{fr['obs_step']:04d}_{view}.jpg") as im:
                        frame[cam] = np.asarray(im.convert("RGB"))
                ds.add_frame(frame)
            ds.save_episode()
        ds.finalize()
        manifest["counts"][split] = {"episodes": len(items), "frames": sum(len(f) for _, f, _ in items)}
    manifest["counts"]["by_use"] = Counter(e["use"] for e in manifest["episodes"])
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))
    print(json.dumps(manifest["counts"], indent=1, default=str))


if __name__ == "__main__":
    main()
