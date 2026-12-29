# SeriesLegRobot - MuJoCo Dual-Controller Simulator

**PPO + PD Angled-Curb Edition (SUMMIT)**: [Pass Rates](summit_study/Comparison.html) · [Training & Retest Notes](SUMMIT.md) · [All Records](summit_study/all_runs.csv). Launch `run_arena.cmd` and press `F4` to rotate 80 validation maps. Policy entry: `summit_policy.py`; evaluation: `summit_eval.py`.

**Earlier Study Archives:**
- **PASS**: [Pass Rates](pass_study/Comparison.html) · [Notes](PASS.md) · [Records](pass_study/all_runs.csv) (`F5` rotates 50 maps; `pass_policy.py` / `pass_eval.py`)
- **STABLE**: [Notes](STABLE.md) · [Comparison](stable_study/Comparison.html) · [All Jumps](stable_study/all_jumps.csv) · [All Runs](stable_study/all_runs.csv) (`F6` rotates 100 maps; `stable_corner.py`)
- **REWARD**: [Notes](REWARD.md) · [Comparison](reward_study/Comparison.html)
- **CONTINUATION**: [2,000-Round Study](CONTINUATION.md) · [Records](continuation_study/all_runs.csv)
- **RECOVERY**: [Notes](RECOVERY.md) · [Replay](recovery_study/Replay.html) · [Report](recovery_study/Recovery.pdf)
- **ARENA**: [Notes](ARENA.md) · [Report](arena_study/Study.pdf) · [Explorer](arena_study/Explore.html)
- **TERRAIN**: [5 Straight Terrains & 400 Runs](TERRAIN.md)

## Quick Start

Double-click `run_arena.cmd` (or `run_ppo_pd.cmd` for flat ground). Click **LQR / PPO + PD** at the top left or press **Tab** to switch controllers mid-run while preserving pose, velocity, scene, clock, and camera. If a jump or climb is active, switching waits until stabilization; press **Tab** again to cancel.

| Feature | LQR | PPO + PD |
|---|---|---|
| Launchers | `run_lqr.cmd`, `run_step_60mm.cmd` | `run_ppo_pd.cmd`, `run_arena.cmd` |
| Rate | 300 Hz (6 physics substeps) | 180 Hz policy + 1800 Hz motor PD inner loop |
| Q / E | Retract / extend legs | Decrease / increase speed limit (0.1 m/s step) |
| F | Reset leg length to 100 mm | Reset drive limit to 1.0 m/s |
| Forward Cmd | Scales with leg length (0.60–1.50 m/s) | 0.6–1.5 m/s (Shift = 1.5 m/s) |
| Pivot Turn | 9 rad/s | 3 rad/s (Shift + A/D = 9 rad/s) |

Shared controls: `W/S` drive, `A/D` steer, `Space` jump, `B` flat ground, `N` random curb, `[ / ]` curb height, `R` reset, `L` joint load panel, `K` live/peak, `J` torque/force curves, `P` pause, `M` 0.25x slow motion, `V` camera cycle, `C` CoM markers, `T` 5° tilt test, `Esc` exit.

## Architecture & Physical Model

Both controllers share the same 3.442 kg robot model (`scene.xml`) simulated at 1800 Hz:
- Body envelope: 161.5 x 130.9 x 87.2 mm; hip spacing: 152.9 mm; link lengths: 100.2 mm each; leg length range: 61.9–141.5 mm (nominal 100 mm).
- Wheels: 71.1 mm diameter, 19.1 mm width, 184.0 mm track.
- Masses: body 1.816 kg; each thigh 0.591 kg, shank 0.187 kg, wheel 0.035 kg; total 3.442 kg.
- Coordinates: +X forward, +Y left, +Z up (SI units).
- Torque limits: wheels ±0.6 N·m; hip/knee up to ±2.0 N·m during climb/jump. Passive knee spring: 0.93337 N·m/rad, mirrored rest angle ±0.84946 rad.

### PPO + PD Inner Loop Gains

| Target | Kp (N·m/rad) | Kd (N·m·s/rad) |
|---|---:|---:|
| Nominal hip / knee | 10 | 0.030 |
| Jump hip / knee | 18 | 0.008 |
| Fast-roll initial hip | 20 | 0.008 |
| Fast-roll initial knee | 23 | 0.020 |
| Left / right wheels | 0.015 | 0.008 |

Diagrams: [PNG](diagrams/PPO-PD-architecture.png) · [SVG](diagrams/PPO-PD-architecture.svg) · [draw.io](diagrams/PPO-PD-architecture.drawio) · [Gray SVG](diagrams/PPO-PD-control-gray.svg).

## Verification Commands

From `BalanceJump` (use `..\runtime\python.exe` in the portable package):

```powershell
..\runtime\python.exe -B -X utf8 view.py --controller ppo_pd --step-mm 60
..\runtime\python.exe -B -X utf8 verify_pd.py --jobs 6
..\runtime\python.exe -B -X utf8 verify_turn.py --csv steering_results.csv
..\runtime\python.exe -B -X utf8 verify_switch.py --ui
```

See [TRAINING.md](TRAINING.md) for Linux retraining instructions. All results are from MuJoCo simulation only; no physical hardware validation has been performed.
