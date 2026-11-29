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
