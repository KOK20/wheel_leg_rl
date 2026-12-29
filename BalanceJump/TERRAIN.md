# Five Random Straight Terrains - LQR vs PPO + PD

Double-click `run_terrain_compare.cmd` to open the mixed terrain track. Press **Enter** to run LQR followed by PPO + PD on the exact same route and compare results.

## Route Selection

| Key | Terrain | Geometry per Seed |
|---|---|---|
| 1 | Rough Road | 2.1–2.8 m heightfield, ~50 mm grid, ±2.5 to ±7.0 mm bumps |
| 2 | Uphill | Two uphill ramps: 3.5°–8.5° then 9.0°–14.5°, 0.85–1.20 m each |
| 3 | Downhill | Two downhill ramps with matched magnitude/length ranges |
| 4 | Steps | Random 25–60 mm up-step and down-step, 1.65–2.05 m deck |
| 5 | Mixed | Rough surface (±1.5 to ±4.0 mm) + 4°–9° ramps + 25–60 mm steps |

Controls: `G` new seed, `, / .` adjacent seeds, `R` reset, `X` toggle 1.0 / 0.6 m/s compare speed, `Enter` run/cancel paired comparison, `P` pause, `M` slow motion.

## Training Before vs After (PPO + PD)

| Terrain | Orig 1.0 m/s | Orig 0.6 m/s | Held-Out 1.0 m/s | Held-Out 0.6 m/s |
|---|---:|---:|---:|---:|
| Rough Road | 20 → 20 | 20 → 20 | 30 → 30 | 30 → 30 |
| Uphill | 20 → 20 | 20 → 20 | 30 → 30 | 30 → 30 |
| Downhill | 20 → 20 | 20 → 20 | 30 → 30 | 30 → 30 |
| Steps | 18 → 20 | 20 → 20 | 30 → 30 | 28 → 29 |
| Mixed | 2 → 20 | 6 → 18 | 6 → 29 | 9 → 30 |
| **Total** | **80 → 100 / 100** | **86 → 98 / 100** | **126 → 149 / 150** | **127 → 149 / 150** |

Data: [terrain_comparison.csv](terrain_comparison.csv), [terrain_samples.csv](terrain_samples.csv), [terrain_samples_06.csv](terrain_samples_06.csv), [training/terrain/before.csv](training/terrain/before.csv), [training/terrain/after.csv](training/terrain/after.csv).

## Remaining Failures (4 of 500)

| Terrain | Seed | Speed | Outcome | End Position |
|---|---:|---:|---|---:|
| Mixed | 20261225 | 0.6 m/s | Fall | 6.98 m |
| Mixed | 20261228 | 0.6 m/s | Finish Unstable | 9.81 m |
| Mixed | 82012 | 1.0 m/s | Finish Unstable | 9.93 m |
| Steps | 82009 | 0.6 m/s | Finish Unstable | 5.82 m |

## Batch Retest

Double-click `batch_terrain_test.cmd` (400 runs, saved to `BalanceJump/terrain_results.csv`), or run from `BalanceJump`:

```powershell
.\launch.cmd --terrain curbs --seed 20261225
..\runtime\python.exe -B -X utf8 terrain_test.py --terrain mixed curbs --seed 20261216 --count 20 --speed 1.0 0.6 --jobs 6 --csv repeat.csv
..\runtime\python.exe -B -X utf8 verify_terrain.py --ui
```

Pass criteria: both wheel centers cross the finish line and stay loaded (>1 N each) with |pitch|, |roll| ≤ 10° for 0.30 s. Tilt ≥ 65° counts as a fall.
