# SeriesLegRobot - High Angled Curb & Overall Pass Rate (SUMMIT)

[Comparison HTML](summit_study/Comparison.html) · [PassRates.csv](summit_study/PassRates.csv) · [all_runs.csv](summit_study/all_runs.csv) · [summary.json](summit_study/summary.json)

| Metric | Legacy LQR | Previous RL | Current RL |
|---|---:|---:|---:|
| Overall Pass Rate | 52.29% | 80.00% | **81.54%** |
| Angled Curb | 50.47% | 85.78% | **87.97%** |
| 35–60 mm Angled Curb | 34.26% | 79.28% | **83.27%** |
| Single-Wheel Recovery | 27.03% | 95.16% | **95.31%** |
| Jump Success Rate | 74.06% | **90.63%** | **90.63%** |

## Paired Validation (80 Maps, 11,520 Runs)

Three controllers were tested across 80 new random map seeds (16 per terrain family; 32 arena tasks + 16 short-rig curb tasks per seed, 3,840 tasks/controller).

- Overall passes: 2,008 (LQR), 3,072 (Prev RL), 3,131 (Current RL). Paired 95% CI vs Prev RL: +0.89 to +2.19 pp.
- Angled curbs (640): 323, 549, 563 (95% CI: +0.00 to +4.53 pp).
- 35–60 mm angled curbs (251): 86, 199, 209 (95% CI: -0.81 to +8.76 pp).
- Single-wheel curb (640): 173, 609, 610.
- Jumps (320): 237, 290, 290.
- Falls dropped from 436 (Prev RL) to 390 (Current RL); mean RMS tilt dropped from 4.59° to 4.26°.

## Training & Deployment

Two discrete PPO action selectors were updated while keeping jump, landing, drive, and PD gains fixed:
- Straight collision selector (inherited from round 75, hidden layer widened 48 → 112) chooses among 8 recovery plans at control cycle 49.
- Turning collision selector (89-D input) chooses among 7 responses from 3 frames of feedback.
- Jointly trained for 2,000 rounds (2,048,000 decisions, 8,000 optimizer updates) over 53,321+ simulated branches.
- Selected EMA weights: straight round 1,600 and turning round 1,200 (`summit_study/selection.json`).

## Reproduction

Double-click `run_arena.cmd` and press `F4` to rotate the 80 validation maps.

```sh
python verify_summit.py
python summit_eval.py --jobs 8 --out repeat.csv
python summary_summit.py
```

Note: Reference results were generated on Linux; cross-platform floating-point differences may change individual borderline collisions.
