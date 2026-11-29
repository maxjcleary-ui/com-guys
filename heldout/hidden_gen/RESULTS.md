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
