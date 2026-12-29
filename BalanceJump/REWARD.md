# SeriesLegRobot - Wheel Support & Landing Reward Optimization (REWARD)

[Comparison HTML](reward_study/Comparison.html) · [all_runs.csv](reward_study/all_runs.csv) · [summary.json](reward_study/summary.json) · [selection.json](reward_study/selection.json) · [audit.json](reward_final/audit.json)

Overall pass rate rose from 66.81% to **76.46%** (LQR: 54.51%). Angled 35–60 mm curb passes jumped from 4/84 to **53/84** (LQR: 25/84). Fall rates were 12.36% (new), 11.67% (prev), and 12.92% (LQR).

## Independent Test Results (30 Seeds, Passed / Falls)

| Task | Trials | LQR | Prev PPO + PD | Current PPO + PD |
|---|---:|---:|---:|---:|
| All | 1,440 | 785 / 186 | 962 / 168 | 1,101 / 178 |
| Angled Curb | 240 | 126 / 6 | 94 / 1 | 170 / 9 |
| Angled 30–60 mm | 120 | 42 / 6 | 4 / 1 | 71 / 9 |
| Angled 35–60 mm | 84 | 25 / 5 | 4 / 0 | 53 / 9 |
| Single-Wheel Curb | 240 | 66 / 9 | 184 / 11 | 226 / 2 |
| Single 30–60 mm | 120 | 3 / 8 | 73 / 10 | 115 / 1 |
| Jump & Land | 120 | 86 / 8 | 102 / 7 | 101 / 7 |
| 3-Point Patrol | 180 | 91 / 44 | 103 / 38 | 108 / 50 |
| 4-Point Arena | 180 | 73 / 56 | 107 / 46 | 112 / 50 |
| Disturbed Patrol | 180 | 98 / 45 | 108 / 40 | 112 / 42 |
| Tracking | 120 | 65 / 18 | 84 / 25 | 92 / 18 |
| Push Recovery | 180 | 180 / 0 | 180 / 0 | 180 / 0 |

Selected checkpoints: `early400` and `landing300` (from four 500-round branches, 9.6M policy steps total). Validation seeds: `1195274274`, `1276976512`, `415848636`. Paired bootstrap 95% CI for overall pass-rate gain: +8.68 to +10.56 pp.

## Reproduction

```sh
python view.py --controller ppo_pd --terrain scree --seed 29172507
python verify_reward.py
python reward_eval.py --jobs 8 --out repeat_reward.csv
```
