# Held-out suite results (organizers' engine + rc_runner.practice --judged, seed 0)

Partial: the Mac was oversubscribed (load 20-45, then 315 by 07:10 UTC), so only the first tasks finished.
Protective stops: 0 in every finished episode (no `protective_stop` in any journal).

## vs 075cfdd (old baseline; candidate f3e4fe2, same grounding as d27c0b6 before the rebase)

| Task (split) | Phrasing drawn for seed 0 | 075cfdd | f3e4fe2 |
|---|---|---|---|
| tune_washer_tray_leave_bolt | "Place the washer in the tray; do not move the bolt." | success (231 steps) | success (231) |
| tune_nut_to_hex | "Align the nut with its matching pocket in the fixture." | fail (arm holds) | success (191) |
| tune_bolt_to_bore | "Put the bolt into the bore that fits it." | fail (arm holds) | fail: grasped, lifted, transport plan failed |
| test_bolt_to_bore | "Align this fastener with its matching hole in the fixture." | not reached | fail: same as tune |
| test_ring_to_bin_leave_nut | "Place the flat washer in the container and don't touch the nut." | not reached (text router: hold) | success (225) |

## vs 44fada0 (overnight/modular-v2, new baseline; candidate d27c0b6 = rebased onto it)

| Task (split) | 44fada0 | d27c0b6 |
|---|---|---|
| tune_washer_tray_leave_bolt | success (231) | success (231) |
| tune_nut_to_hex | running at 07:10 | success (291) |

Remaining tasks were still running at 07:10 UTC; public seeds 100-107 not run yet (public routing is identical to
the baseline by construction: all 25 public phrasings route the same, `tools/route_trace.py`).

## merge/0814 53f0a64 (tray-robust + hidden-gen grounding), seeds 0-1, policy env: evalenv (old)

TEST split (5 files, 10 episodes): 4/10 success, harness total 31.4. Protective stops 0.

| Test task | s0 | s1 | Score | Failure |
|---|---|---|---|---|
| test_fastener_to_tray | fail | success | 49.5 | s0 "Pick up the part..." frozen (tray skill: no single candidate) |
| test_larger_bolt_to_tray | fail | fail | 0 | both frozen (tray skill: no candidate) |
| test_nut_hex_and_washer_tray | fail | fail | 7.5 | moves; partial |
| test_ring_to_bin_leave_nut | success | success | 100.1 | |
| test_bolt_to_bore | fail | fail | 0 | grasp_check rejects (gripper 0.325-0.327 > M24 band .31); fixed by fixture-align in 164bd28 |

TUNE split (7 files, 14 episodes): 6/14 success, harness total 40.9. Protective stops 0.

| Tune task | s0 | s1 | Score |
|---|---|---|---|
| tune_smaller_part_to_tray | success | success | 98.9 |
| tune_washer_tray_leave_bolt | success | success | 99.1 |
| tune_nut_to_hex | success | success | 84.8 |
| tune_bolt_and_nut_to_tray | fail (bolt placed, then frozen on the nut) | fail (frozen) | 3.75 |
| tune_nut_to_tray | fail (frozen) | fail (frozen) | 0 |
| tune_washer_on_standing_bolt | hold (no skill, by design) | hold | 0 |
| tune_bolt_to_bore | fail (grasp_check) | fail | 0 |

## 32c9f39 (exp/hidden-gen-2 = 53f0a64 + nut fixes), policy env: judgedenv (Python 3.12, judged pins)

Fix driven by the tune freezes: a single nut that fits several size templates within 0.03 kept no candidate.
| Tune task | s0 | s1 | Score (was on 53f0a64/evalenv) |
|---|---|---|---|
| tune_nut_to_tray | success | fail | 49.3 (0) |
| tune_bolt_and_nut_to_tray | fail, 7.5 | fail, 7.5 | 7.5 (3.75) |
Confound: env changed with the code. Test split not yet run on 32c9f39.

## exp/hidden-gen-5 e8f4e74 (cand/0914b a2b8e09 + two-bolt fix), judgedenv, engine 8093 verified

New tune file `tune_smaller_bolt_to_tray` (M16 target vs M30 decoy along x; smaller/M16/shorter phrasing).
Before the fix all 4 seeds froze (tray skill: no bolt; offline check). On d2ccac6: 3/4, total 72.7 (seed 3: grasp
missed, then hold). e8f4e74 picks the same targets on these seeds (offline check), not re-run in the harness.

Held-out TEST, seeds 0-1, e8f4e74: 8/10, total 76.5, 0 protective stops (hidden-gen-4: 6/10, 56.5).
| Test task | s0 | s1 | Score (hidden-gen-4) |
|---|---|---|---|
| test_larger_bolt_to_tray | success | success | 100.0 (0) |
| test_fastener_to_tray | success | success | 98.7 (98.7) |
| test_nut_hex_and_washer_tray | success | fail, 7.5 | 44.4 (44.4) |
| test_ring_to_bin_leave_nut | success | success | 100.1 (100.1) |
| test_bolt_to_bore | success | fail | 39.1 (39.1) |
Split note: the intermediate d2ccac6 dropped test_fastener_to_tray to 0/2 (generic noun: the loose bolt fit landed on
the nut). e8f4e74 only narrows the new fit to requests that name a bolt; that regression was seen on the test split.

Public test seeds 100-107, e8f4e74: total 79.1, bolt_to_tray 8/8 (98.7), bolt_and_nut_to_fixture 6/8 (59.6;
seeds 100, 103 fail), 0 protective stops. Same as hidden-gen-4.
