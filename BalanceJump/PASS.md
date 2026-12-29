# SeriesLegRobot - Pass-Rate Validation (PASS)

[Comparison Table](pass_study/Comparison.html) · [PassRates.csv](pass_study/PassRates.csv) · [all_runs.csv](pass_study/all_runs.csv) · [summary.json](pass_study/summary.json) · [policy.json](pass_study/policy.json)

| Metric | Legacy LQR | Previous RL | Current RL |
|---|---:|---:|---:|
| Overall Pass Rate | 51.00% | 76.08% | **79.13%** |
| Angled Curb | 50.50% | 71.50% | **81.00%** |
| 35–60 mm Angled Curb | 33.99% | 61.44% | **75.82%** |
| Single-Wheel Recovery | 22.50% | 92.25% | **95.50%** |
| Jump Success Rate | 75.50% | 86.00% | **88.50%** |

## Protocol

Each controller completed 2,400 paired MuJoCo simulations across 50 held-out random map seeds (10 per terrain family; 32 arena tasks + 16 short-rig curb tasks per seed). Overall passes: 1,224 (LQR), 1,826 (Prev RL), 1,899 (Current RL). Paired bootstrap 95% CI for overall pass-rate gain vs Prev RL: +1.92 to +4.17 pp.

- Angled curbs: 12°–43°, speed 0.60–1.00 m/s; 35–60 mm subset has 153 trials.
- Jumps: stationary, ±0.55 m/s, and +0.80 m/s; requires ≥ 55 ms flight, ≥ 60 mm clearance, and 0.30 s final stabilization.
- Falls: 252 (Prev RL) vs 275 (Current RL); mean RMS tilt: 4.42° vs 4.50°.

## Model & Reproduction

Four continuous PPO branches (500 rounds each, 9.6M samples) plus a discrete selector trained on 1,509 collision states x 8 actions (12,072 branches, 250 rounds). Selected: selector round 75 and landing round 350.

Double-click `run_arena.cmd` and press `F5` to rotate the 50 maps from this study.

```sh
python verify_pass.py
python pass_eval.py --jobs 8 --out repeat.csv
python summary_pass.py
```
