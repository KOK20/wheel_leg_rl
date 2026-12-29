# SeriesLegRobot - PPO + PD 2,000-Round Continuation

The selected policy passed 33 additional tasks and had 28 fewer falls across 1,440 held-out tasks, driven primarily by single-wheel curb recovery. High angled curbs (30–60 mm) remained unreliable (3/120).

Data: [all_runs.csv](continuation_study/all_runs.csv) · [summary.json](continuation_study/summary.json) · [audit.json](continuation_runs/audit.json) · [selection.json](continuation_study/selection.json) · [policy.json](continuation_study/policy.json)

## Quick Start

Double-click `run_arena.cmd` to start PPO + PD. Press `F6` to rotate the 30 maps from this study, `F7` for the previous 30 maps, `Y` for the initial 10 maps.

## Independent Validation (30 Seeds, Passed / Falls)

| Task | Trials/Controller | LQR | Prev PPO + PD | Current PPO + PD |
|---|---:|---:|---:|---:|
| All | 1,440 | 775 / 191 | 926 / 205 | 959 / 177 |
| 3-Point Patrol | 180 | 91 / 41 | 111 / 41 | 111 / 36 |
| Disturbed Patrol | 180 | 88 / 45 | 111 / 36 | 113 / 42 |
| Tracking | 120 | 73 / 20 | 83 / 25 | 84 / 22 |
| Push Recovery | 180 | 180 / 0 | 180 / 0 | 180 / 0 |
| 4-Point Arena | 180 | 71 / 60 | 99 / 58 | 99 / 57 |
| Jump & Land | 120 | 87 / 6 | 101 / 7 | 100 / 6 |
| Angled Curb | 240 | 127 / 2 | 90 / 16 | 88 / 3 |
| (30–60 mm subset) | 120 | 44 / 2 | 5 / 15 | 3 / 3 |
| Single-Wheel Curb | 240 | 58 / 17 | 151 / 22 | 184 / 11 |
| (30–60 mm subset) | 120 | 2 / 16 | 47 / 21 | 76 / 10 |

Overall pass rate rose from 64.31% to 66.60% (LQR: 53.82%), paired 95% CI: +0.90 to +3.54 pp. Fall rate dropped from 14.24% to 12.29%.

## Training & Reproduction

Four branches (`hook`, `brace`, `split`, `touchdown`) were continued for 500 rounds each (150 parallel envs x 36 policy steps, 10.8M samples total). Selected checkpoints: `hook@100` and `touchdown@150`. Validation seeds: `525621960`, `1681544028`, `650726395`.

```sh
python view.py --controller ppo_pd --terrain scree --seed 82329308
python verify_2000.py
python continuation_eval.py --jobs 8 --out rerun_2000.csv
```
