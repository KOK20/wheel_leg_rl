# SeriesLegRobot - 2D Arena Experiments

For newer versions see [SUMMIT.md](SUMMIT.md), [PASS.md](PASS.md), [STABLE.md](STABLE.md), [REWARD.md](REWARD.md), [CONTINUATION.md](CONTINUATION.md), and [RECOVERY.md](RECOVERY.md).

Double-click `run_arena.cmd` to enter the 2D arena (Gravel Trench, PPO + PD). Open [Explore.html](arena_study/Explore.html) offline to inspect all 960 archived trials, and see [Study.pdf](arena_study/Study.pdf).

## Controls

| Input | Action |
|---|---|
| `W/S`, `A/D`, `Space` | Drive, differential steer, jump |
| `Tab` | Switch between LQR and PPO + PD once stable |
| `Z`, `1–5` | Switch to straight tracks (1–5) |
| `6–0` | Gravel Trench, Cross Ridges, Split Paving, Staggered Plateaus, Composite Hills |
| `G`, `,`, `.` | Random new seed, previous seed, next seed |
| `Y` | Rotate the 10 held-out arena validation maps |
| `U` | Toggle continuous random patrol |
| `O`, `I`, `X` | Toggle 3-point vs 4-point task, route 1–6, cruise cap 0.85/0.60 m/s |
| `Enter` | Paired LQR vs PPO + PD comparison |
| `R`, `P`, `V`, `L` | Reset, pause, camera cycle, joint load panel |

## Held-Out Results (10 Arenas, 960 Runs)

| Passed per Controller | LQR + VMC | Pre-FT PPO + PD | New PPO + PD |
|---|---:|---:|---:|
| 3-Point Patrol | 31/60 | 34/60 | 38/60 |
| Disturbed Patrol | 30/60 | 33/60 | 38/60 |
| Tracking | 20/40 | 23/40 | 27/40 |
| **Mobile Subtotal** | **81/160** | **90/160** | **103/160** |
| Push Recovery | 60/60 | 60/60 | 60/60 |
| Jump & Land | 32/40 | 13/40 | 13/40 |
| **Main 5-Task Total** | **173/260** | **163/260** | **176/260** |
| Supplementary 4-Point | 21/60 | 27/60 | 30/60 |

Pass criteria require continuous 0.30 s final stabilization (tilt < 10°, |v| < 0.20 m/s, |yaw rate| < 0.35 rad/s, wheel loads > 1 N each). Tilt ≥ 60° counts as a fall. Jumps require ≥ 60 mm peak clearance and ≥ 55 ms flight.

## Training & Reproduction

```bash
bash train.sh arena
python arena_benchmark.py --jobs 8 --csv rerun.csv
python arena_benchmark.py --tasks square --jobs 8 --csv extra.csv
python terrain_test.py --terrain curbs --seed 9041372 --count 30 --speed .6 1.0 --jobs 8 --csv curbs_rerun.csv
python verify_arena.py
python study_analysis.py
```

Note: Source/weight/map hash checks in `arena_benchmark.py` and `study_analysis.py` were removed in this English release.
