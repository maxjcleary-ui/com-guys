# Overnight log, 2026-11-29

One entry per hourly submission: code change, score, why, what next.
Local checks: in-process `tools/eval_modular.py` against the a4979fc pack engine (the "new safety limits" pack), MuJoCo 4.0.1 on macOS.

## 02:10 diagnosis of run #212 (0.00)

- Run #212 was `submit/mt3-v1` (4f0d5d4, `policy.baseline:BaselinePolicy`), not the modular policy.
- All 8 public reps: MISSED, 1200 steps, no protective stop. The joint limits were not the cause:
  mt3's J3_RANGE (-155, -35) deg sits inside SAFETY.md's [-160, -30]; the modular policy uses exactly [-160, -30]
  and a 1 cm inset on every safety-box plane (`policy/modular/motion.py:15-16, 47`).
- Local replay of `submit/modular-v1.2` (075cfdd, best 12.77) on the new pack, bolt_to_tray seeds 0-7:
  6/8 success (washers 1,3,5,7; lying bolts 2,4; 97.6-102.1 pts), 0 protective stops, 0 clamps.
  Seeds 0 and 6 fail: the bolt spawns standing upright; `localize_part` models a lying bolt and also needs both
  side cameras (seed 0: the fixture hides it from the left camera), so the policy holds still for 1200 steps.

Next: resubmit 075cfdd as the verified baseline; then handle upright bolts.

## 02:48 slot: not ours (run #227 by the parallel session)

- At 02:43 another session (owner's GitHub account, branch `overnight/modular-v2`, commit 44fada0) submitted run #227.
  Its commit message: bolt_and_nut_to_fixture 20/24 locally (mean 65.1, was 16/24), bolt_to_tray 12/16, 0 stops.
  I did not submit 075cfdd: the slot was used and 44fada0 supersedes it.
- Baseline 075cfdd, given harness, test seeds 100-107 (partial): bolt_to_tray 5/8 (fails 100, 102, 104);
  bolt_and_nut_to_fixture 1/6 so far (104: 79.7). 0 protective stops.
- Coordination message to that session was held (different permission mode), so: one submitter rule. At each
  slot, submit only if the team has not already submitted in it.
- All four exp/ sessions told to rebase onto overnight/modular-v2 @44fada0, now the baseline.

Next: read #227's score (~03:00); compare session reports at 03:33; next slot ~03:43.

## 07:20 catch-up (the Mac slept or stalled 03:00-07:10; ticks fired 3.5 h late, 4 slots lost)

- Run #227 (44fada0, by the parallel session): **13.16**. bolt_to_tray 99.82 (4/4); bolt_and_nut_to_fixture 4.06
  (0/4, partial 7.5 / 0 / 8.7 / 0); hidden 0 / 0.94 / 0 / 0. The local "20/24 fixture" claim did not hold when judged.
- Baseline 075cfdd, given harness, test 100-107: bolt_to_tray 62.4 pts (5/8), bolt_and_nut 14.0 pts (1/8). 0 stops.
- Run #279 at 07:14: d9bf6d1 (44fada0 + diagnostics print), again submitted by the parallel session. User says the
  orchestrator submits from now on; that session cannot receive my messages (permission mode differs).
- Candidates:
  - tray-robust `exp/tray-robust-v2` 2fc9024: claims bolt_to_tray 8/8 on 100-107. My recheck of the baseline's
    failed seeds 100/102/104: 2/3 (102 still fails); selftest ALL PASS.
  - hidden-gen d27c0b6: grounding by noun, leave-clauses, size relations. Held-out tune/test: nut-to-hex and
    washer-to-container now succeed; bolt-to-bore fails at the transport plan.
  - Merged both: `merge/0814` 53f0a64 (conflicts resolved: single lying-bolt fit, upright fallback). Selftest ALL PASS.
    Test-split run in progress: /private/tmp/claude-501/dbg/m0814_test.err.
- caffeinate -i running until 12:45 so idle sleep cannot stall the loop again.

Next: submit 53f0a64 at 08:14 if it is >= 44fada0 on the test split with 0 stops; else 2fc9024.

## 07:30 VLA track paused

- exp/vla: LeRobot v3 dataset ds_v1 (train 14 episodes / 1611 frames, val 2 / 221; train seeds 1000+ only),
  SmolVLA loads offline with the judged lerobot 0.7.0 / transformers 5.22.2 when a vlm/ folder ships in the model
  repo; 7 s per 16-step chunk on CPU (too slow for the /act budget), training needs a GPU; Modal not signed in.
- Will not beat the scripted policy by 12:30, so paused to free CPU for the scripted candidates. Pipeline and data kept
  for after the event (`modal token new`, then tools/vla/modal_train.py).
