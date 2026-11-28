"""Score a running policy on the engine's tasks (public + mounted mock hidden packs), judges' weighting.

Engine: python -m rc_engine --task-packs heldout/packs/mock_a   (or the Modal engine with RC_TASK_PACK=mock_a)
Policy: your policy server on :8080 (python -m rc_sdk ... or the practice tool's container)
    python heldout_eval.py --engine URL --policy URL [--profile eval] [--seeds 0-3] [--tasks a,b] [--max-steps N]
Uses the organisers' runner (runner/rc_runner): hidden tasks weigh 1.5x, one mean per task.
"""
import argparse
import json
import sys

from rc_runner.engine_client import EngineClient
from rc_runner.episode import EpisodeSettings
from rc_runner.policy_client import PolicyClient
from rc_runner.practice import parse_seeds, practice, report

ap = argparse.ArgumentParser()
ap.add_argument("--engine", default="http://127.0.0.1:8090")
ap.add_argument("--policy", default="http://127.0.0.1:8080")
ap.add_argument("--profile", default="eval", choices=("public", "eval"))
ap.add_argument("--seeds", default="0-3")
ap.add_argument("--tasks", default="")
ap.add_argument("--max-steps", type=int, default=None)
a = ap.parse_args()
settings = EpisodeSettings(episode_timeout=90.0, judged=True, max_steps=a.max_steps, camera_configuration="three_view")
score, results, failure = practice(EngineClient(a.engine), PolicyClient(a.policy, act_timeout=10.0, connect_timeout=5.0, retries=0),
                                   tasks_filter=[t for t in a.tasks.split(",") if t] or None, seeds=parse_seeds(a.seeds),
                                   journal_dir=None, settings=settings, episode_options={"profile": a.profile})
print(json.dumps(report(score, results), indent=1, default=str))
sys.exit(1 if failure else 0)
