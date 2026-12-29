# SeriesLegRobot - Jump Landing & Drive Stability (STABLE)

[Comparison HTML](stable_study/Comparison.html) · [all_runs.csv](stable_study/all_runs.csv) · [all_jumps.csv](stable_study/all_jumps.csv) · [summary.json](stable_study/summary.json) · [audit.json](stable_runs/audit.json)

Jump success rate rose from **84.25% to 88.25%** across 100 maps (400 jumps/controller). Tilt RMS within 0.6 s post-landing dropped from 3.99° to **3.45°**, while mean peak clearance stayed at 124.1 mm.

## Jump Results (100 Maps, Passed / Falls)

| Task | Trials | LQR | Prev PPO + PD | Current PPO + PD |
|---|---:|---:|---:|---:|
| All Jumps | 400 | 291 / 19 | 337 / 22 | 353 / 17 |
| Standing | 100 | 100 / 0 | 99 / 0 | 100 / 0 |
| Forward 0.55 m/s | 100 | 73 / 5 | 88 / 3 | 90 / 2 |
| Reverse 0.55 m/s | 100 | 64 / 3 | 85 / 11 | 89 / 6 |
| Forward 0.80 m/s | 100 | 54 / 11 | 65 / 8 | 74 / 9 |

## Full Suite Results (40 Maps, 1,920 Tasks/Controller)

| Task | Trials | LQR | Prev PPO + PD | Current PPO + PD |
|---|---:|---:|---:|---:|
| All Tasks | 1,920 | 1,008 / 254 | 1,461 / 225 | 1,464 / 214 |
| Angled Curb | 320 | 185 / 4 | 238 / 10 | 238 / 10 |
| Single-Wheel Curb | 320 | 81 / 15 | 293 / 6 | 293 / 6 |
| Jump & Land | 160 | 117 / 7 | 138 / 10 | 144 / 6 |
| 3-Point Patrol | 240 | 100 / 64 | 146 / 56 | 149 / 56 |
| 4-Point Arena | 240 | 87 / 72 | 134 / 74 | 137 / 60 |
| Disturbed Patrol | 240 | 104 / 63 | 144 / 47 | 144 / 48 |
| Tracking | 160 | 94 / 29 | 128 / 22 | 119 / 28 |
| Push Recovery | 240 | 240 / 0 | 240 / 0 | 240 / 0 |

Selected: `settle450`, `turn300`, `gentle` (4 branches x 500 rounds, 9.6M policy steps total).

## Reproduction

```sh
python view.py --controller ppo_pd --terrain scree --seed 53902961
python verify_stable.py
python stable_corner.py --jobs 8 --out full_repeat.csv
```
