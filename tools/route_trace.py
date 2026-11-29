"""Static text-routing printout (no images, no sim): how the grounding regexes route each instruction.
Not an evaluator; reported numbers come from the organizers' harness only. Usage: route_trace.py DIR [GLOB]
"""
import json, sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1] / "rc_sdk")]
from policy.modular.bolt_skill import bore_request
from policy.modular.fixture_skill import nut_request
from policy.modular.grounding import LEAVE, SEAT, STACK, TRAY, excluded_kinds, fixture_requests, tray_requests

for path in sorted(Path(sys.argv[1]).glob(sys.argv[2] if len(sys.argv) > 2 else "*.json")):
    task = json.loads(path.read_text())
    for text in task.get("instructions") or [task["instruction"]]:
        text = text if isinstance(text, str) else text["text"]
        t = text.casefold()
        size, bore, tray = nut_request(t), bore_request(t), tray_requests(t)
        pocket, any_bore = fixture_requests(t)
        size = pocket if size is None else size
        bore = any_bore if bore is None else bore
        fallback = size is None and bore is None and not tray and not (STACK.search(t) and not TRAY.search(t))
        plan = []
        if size is not None: plan.append(f"nut->pocket({size})")
        if bore is not None: plan.append(f"bolt->bore({bore})")
        if tray: plan.append(f"tray{tray}")
        if fallback: plan.append("goal-view(pocket|bore|tray)")
        if excluded_kinds(t): plan.append(f"exclude{sorted(excluded_kinds(t))}")
        print(f"{path.stem:34s} {' + '.join(plan) or 'HOLD':40s} | {text}")
