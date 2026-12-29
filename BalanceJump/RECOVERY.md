# SeriesLegRobot - Impact Recovery & Jump Landing (RECOVERY)

[Report PDF](recovery_study/Recovery.pdf) · [Interactive Replay](recovery_study/Replay.html) · [all_runs.csv](recovery_study/all_runs.csv) · [conditions.csv](recovery_study/conditions.csv)

## Usage

Double-click `run_arena.cmd` (PPO + PD). Press `F6` to rotate the 30 maps from this study, `Y` for the initial 10 maps, `Tab` to switch LQR, `U` for random patrol, `Enter` for paired comparison.

## Modifications & Results (30 Seeds, 1,440 Tasks/Controller)

- Added `touchdown.npz` for differential jump/landing control and `select.npz` to choose among `split`, `skew`, `brace`, and `hook` impact responses from 13 IMU/motor features.
- Robot model, wheel/knee springs, torque limits, and LQR + VMC are unchanged.

| Passed | LQR | Prev PPO | New PPO |
|---|---:|---:|---:|
| 3-Point Patrol | 87/180 | 105/180 | 110/180 |
| Disturbed Patrol | 79/180 | 107/180 | 110/180 |
| Tracking | 63/120 | 80/120 | 88/120 |
| 4-Point Arena | 67/180 | 98/180 | 105/180 |
| Push Recovery | 180/180 | 180/180 | 180/180 |
| Jump & Land | 90/120 | 50/120 | 98/120 |
| Single-Wheel Curb | 58/240 | 53/240 | 156/240 |
| Angled Curb | 109/240 | 15/240 | 95/240 |
| **Overall Pass Rate** | **50.90%** | **47.78%** | **65.42%** |
| **Overall Fall Rate** | **14.51%** | **16.88%** | **13.75%** |

Bootstrap 95% CI vs LQR: +10.83 to +18.26 pp overall pass rate. Angled curbs of 30–60 mm remained challenging (9/120 vs LQR 37/120).

## Reproduction

```bash
bash train.sh recovery
python recovery_eval.py --jobs 16 --out rerun/batch1
python recovery_eval.py --seed 4486897 --jobs 16 --out rerun/batch2
python recovery_eval.py --seed 635664794 --jobs 16 --out rerun/batch3
python recovery_stats.py
python verify_recovery.py --ui
```
