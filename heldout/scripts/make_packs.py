"""Write two mock hidden-task packs (mock_a, mock_b) using public kit parts plus extra SimReady parts."""
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "packs"
PM = "parts/manifest.json"
EXTRA = Path(__file__).resolve().parent.parent / "extra_parts"  # convert_extra.py output
L, M, N = [0.70, -0.15], [0.70, -0.34], [0.87, -0.07]  # the public spawn regions
J2 = [0.03, 0.02]


def part(id_, kit, xy, jitter=J2, pose=None, yaw_jitter=30):
    spawn = {"xy": xy, "jitter": jitter, "yaw_deg": 0, "yaw_jitter_deg": yaw_jitter}
    if pose:
        spawn["pose"] = pose
    return {"id": id_, "part": kit, "spawn": spawn}


def task(task_id, wire, desc, instructions, parts, goals, **kw):
    return {"task_id": task_id, "kind": "tabletop", "visibility": "hidden", "wire_id": wire, "part_manifest": PM,
            "description": f"MOCK (our guess, not an organiser task). {desc}", "instructions": instructions,
            "parts": parts, "goals": goals, **kw}


PACK_A = [
    task("mock_larger_bolt_m27_trap", "1", "M30x100 into the 35 mm hole; an M27x80 (new SimReady part) also fits that hole and is a decoy.",
         ["Insert the larger bolt into the hole that matches its size.", "Put the bigger bolt in its matching hole.",
          "Seat the longer bolt in the hole that fits it.",
          {"text": "Insert the bolt nearer the tray into the hole that matches its size.", "when": ["nearest:big:tray"]}],
         [part("big", "bolt_m30x100", L, pose={"lying": 2, "leaning": 1, "standing": 1}), part("near_miss", "bolt_m27x80", M)],
         [{"part": "big", "seat": "bore_m30"}],
         decoys=[{"part": "near_miss", "not_in": ["bore_m16", "bore_m24", "bore_m30"]}], spawn_swap=True,
         clutter=[{"part": "nut_m10"}, {"part": "nut_m14"}, {"part": "washer_m10"}]),
    task("mock_larger_nut_m22_trap", "2", "M24 nut into hex_m24; an M22 nut (new part) is a decoy in any pocket.",
         ["Seat the larger nut in the hex pocket that matches its size.", "Put the bigger nut in its matching hex pocket.",
          "Place the larger of the two nuts in the pocket that fits it."],
         [part("nut", "nut_m24", L, pose={"lying": 7, "on_edge": 3}), part("small_nut", "nut_m22", M)],
         [{"part": "nut", "seat": "hex_m24"}],
         decoys=[{"part": "small_nut", "not_in": ["hex_m24", "hex_m30", "hex_m36"]}], spawn_swap=True,
         clutter=[{"part": "washer_m14"}, {"part": "washer_m18"}, {"part": "washer_m22"}]),
    task("mock_washer_then_bolt", "3", "M33 washer over the 35 mm hole, then the M30x100 through it (ordered).",
         ["Lay the washer over the hole that matches it, then insert the bolt through the washer.",
          "Put the washer on its hole first, then push the bolt through it.",
          "Place the washer over the largest hole and seat the bolt through it."],
         [part("washer", "washer_m33", N, jitter=[0.02, 0.03]), part("bolt", "bolt_m30x100", L, pose={"lying": 3, "standing": 1})],
         [{"part": "washer", "seat": "bore_m30"}, {"part": "bolt", "seat": "bore_m30", "on": "washer"}], ordered=True,
         clutter=[{"part": "nut_m10"}, {"part": "nut_m18"}]),
    task("mock_two_bolts_two_holes", "4", "M16x50 into bore_m16 and the new M22x65 into bore_m24.",
         ["Insert both bolts into the holes that match their sizes.", "Put each bolt in the hole that fits it.",
          "Seat the smaller bolt and the larger bolt in their matching holes."],
         [part("small", "bolt_m16x50", L, pose={"lying": 7, "leaning": 3}), part("large", "bolt_m22x65", M)],
         [{"part": "small", "seat": "bore_m16"}, {"part": "large", "seat": "bore_m24"}], spawn_swap=True,
         clutter=[{"part": "washer_m12"}, {"part": "nut_m14"}]),
]

PACK_B = [
    task("mock_three_bolts", "1", "All three public bolts into their holes.",
         ["Insert every bolt into the hole that matches its size.", "Put all three bolts in their matching holes.",
          "Seat each bolt in the hole that fits it."],
         [part("small", "bolt_m16x50", [0.70, -0.13], jitter=[0.02, 0.01]), part("mid", "bolt_m24x70", [0.70, -0.27], jitter=[0.02, 0.01]),
          part("big", "bolt_m30x100", [0.86, -0.36], jitter=[0.02, 0.01])],
         [{"part": "small", "seat": "bore_m16"}, {"part": "mid", "seat": "bore_m24"}, {"part": "big", "seat": "bore_m30"}],
         spawn_swap=True),
    task("mock_stand_bolt_in_tray", "2", "New M18x55 bolt standing on its head in the tray.",
         ["Stand the bolt on its head in the tray.", "Put the bolt in the tray standing upright on its head.",
          "Place the bolt head-down in the tray."],
         [part("bolt", "bolt_m18x55", [0.72, -0.22], jitter=[0.05, 0.05], pose={"lying": 2, "leaning": 1}, yaw_jitter=180)],
         [{"part": "bolt", "seat": "tray", "pose": "standing"}],
         clutter=[{"part": "nut_m22"}, {"part": "washer_m24"}, {"part": "nut_m10"}]),
    task("mock_washer_on_standing_bolt", "3", "M33 washer dropped over a standing M30x100 bolt's shank.",
         ["Put the washer over the standing bolt.", "Drop the washer onto the bolt standing on its head.",
          "Slide the washer down over the upright bolt."],
         [part("bolt", "bolt_m30x100", L, jitter=[0.02, 0.02], pose="standing"), part("washer", "washer_m33", M, jitter=[0.02, 0.02])],
         [{"part": "washer", "on": "bolt"}], clutter=[{"part": "nut_m27"}, {"part": "nut_m14"}]),
    task("mock_largest_nut_m33_trap", "4", "M36 nut into hex_m36; the new M33 nut fits hex_m30 loosely and is a decoy.",
         ["Seat the largest nut in the hex pocket that matches its size.", "Put the biggest nut in its matching pocket.",
          {"text": "Seat the nut nearer the robot in the hex pocket that matches its size.", "when": ["nearest:nut:robot"]}],
         [part("nut", "nut_m36", L, pose={"lying": 7, "on_edge": 3}), part("decoy", "nut_m33", M, pose={"lying": 1, "on_edge": 1})],
         [{"part": "nut", "seat": "hex_m36"}],
         decoys=[{"part": "decoy", "not_in": ["hex_m24", "hex_m30", "hex_m36"]}], spawn_swap=True,
         clutter=[{"part": "washer_m27"}, {"part": "washer_m30"}]),
]


PACK_C = [
    task("mock_leaning_nut_m30_pocket", "1", "M30 nut, often leaning on the fixture, into hex_m30; M27 nut (new) is a decoy.",
         ["Seat the M30 nut in the hex pocket that matches it.", "Put the larger nut in its matching hex pocket.",
          "Place the bigger nut in the pocket that fits it."],
         [part("nut", "nut_m30", L, pose={"lying": 5, "on_edge": 3}), part("decoy", "nut_m27", M)],
         [{"part": "nut", "seat": "hex_m30"}],
         decoys=[{"part": "decoy", "not_in": ["hex_m24", "hex_m30", "hex_m36"]}], spawn_swap=True,
         clutter=[{"part": "washer_m24"}, {"part": "washer_m30"}]),
    task("mock_bolt_m24_vs_m22", "2", "M24x70 into bore_m24; the new M22x65 also fits bore_m24 and is a decoy.",
         ["Insert the M24 bolt into the hole that matches it.", "Put the longer bolt in its matching hole.",
          {"text": "Insert the bolt nearer the robot into the hole that matches its size.", "when": ["nearest:bolt:robot"]}],
         [part("bolt", "bolt_m24x70", L, pose={"lying": 3, "leaning": 1}), part("decoy", "bolt_m22x65", M)],
         [{"part": "bolt", "seat": "bore_m24"}],
         decoys=[{"part": "decoy", "not_in": ["bore_m16", "bore_m24", "bore_m30"]}], spawn_swap=True),
    task("mock_two_nuts_ordered", "3", "M24 nut into hex_m24 then M36 nut into hex_m36 (ordered).",
         ["Put the smaller nut in its hex pocket first, then the larger nut in its pocket.",
          "Seat the small nut, then the big nut, each in the pocket that matches it."],
         [part("small", "nut_m24", L), part("big", "nut_m36", M)],
         [{"part": "small", "seat": "hex_m24"}, {"part": "big", "seat": "hex_m36"}], ordered=True, spawn_swap=True,
         clutter=[{"part": "nut_m10"}, {"part": "washer_m18"}]),
    task("mock_washer_to_tray_many_washers", "4", "M33 washer into the tray among four new look-alike washers (clutter).",
         ["Put the largest washer in the tray.", "Place the biggest washer in the tray.",
          "Move the largest washer into the tray."],
         [part("washer", "washer_m33", L, jitter=[0.04, 0.03])],
         [{"part": "washer", "seat": "tray"}],
         clutter=[{"part": "washer_m30"}, {"part": "washer_m27"}, {"part": "washer_m24"}, {"part": "washer_m22"}]),
]

EVAL = {
    "profile": "eval",
    "light": {"azimuth_deg": 70, "elevation_deg": [40, 85], "intensity": [0.6, 1.4], "kelvin": [3500, 7500], "ambient": [0.7, 1.3]},
    "table_tint": 0.12, "fixture_shade": 0.12, "part_shade": 0.08,
    "camera_jitter": {"pos_m": 0.03, "rot_deg": 3.0}, "sky_rotation": True,
    "rooms": ["workshop", "office", "industrial_bay", "real_cell"],
    "fixture_pose": {"xy_m": 0.06, "yaw_deg": 30},
    "clutter": {"max": 4, "touching": True},
    "part_manifest": PM,
    "clutter_parts": {
        "bolt_and_nut_to_fixture": [{"part": "washer_m14"}, {"part": "washer_m18"}, {"part": "washer_m22"}],
        "bolt_to_tray": [{"part": "nut_m14"}, {"part": "nut_m18"}, {"part": "nut_m27"}],
    },
    "instructions": {
        "bolt_and_nut_to_fixture": ["Get the shorter bolt into its hole and the nut into its pocket.",
                                    "Fit the nut into the pocket that suits it and the small bolt into the hole that suits it."],
    },
    "notes": "MOCK eval profile (our guess): wider than public.json, near the engine caps; extra SimReady clutter.",
}

for name, tasks in (("mock_a", PACK_A), ("mock_b", PACK_B), ("mock_c", PACK_C)):
    d = ROOT / name
    if EXTRA.is_dir():  # refresh the pack-local parts from a new convert_extra.py run
        shutil.rmtree(d / "parts", ignore_errors=True)
        shutil.copytree(EXTRA, d / "parts")
    for old in d.glob("*.json"):
        old.unlink()
    (d / "profiles").mkdir(parents=True, exist_ok=True)
    (d / "profiles" / "eval.json").write_text(json.dumps(EVAL, indent=1))
    for i, t in enumerate(tasks, 1):
        (d / f"{i:02d}_{t['task_id']}.json").write_text(json.dumps(t, indent=1))
    print("wrote", d)
