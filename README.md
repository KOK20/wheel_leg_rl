# SeriesLegRobot — Dual-Controller Simulation & Random Patrol Study

MuJoCo simulation, training code, study archives, and 30-map random patrol evaluation comparing a legacy **LQR** controller against an **RL (PPO + PD)** controller on a series wheel-legged robot.

> **Note:** The bundled Windows Python/MuJoCo runtime (`runtime/`) is excluded from this Git repository. To run with your own Python environment, install dependencies from [`BalanceJump/requirements.txt`](BalanceJump/requirements.txt) (or place the bundled `runtime/` folder back at the repository root to use the `.cmd` launchers directly).

See [`00-README.txt`](00-README.txt) and [`BalanceJump/README.md`](BalanceJump/README.md) for full details.

## 1. Running the Simulation

- `run_arena.cmd` — Start in the PPO + PD 2D arena scene (press `Tab` to switch to LQR).
- `run_lqr.cmd` — Start LQR on flat ground.
- `run_ppo_pd.cmd` — Start PPO + PD on flat ground.
- `run_report_map25.cmd` — Open report map #25 for free driving.
- `run_step_60mm.cmd` — Open the 60 mm step curb scenario.
- `run_terrain_compare.cmd` — Open the mixed straight terrain comparison.
- `frame_replay.html` — Open offline in any browser to inspect frame-by-frame motion comparisons.

### Controls

| Key | Action |
| --- | --- |
| `W` / `S` | Drive forward / reverse |
| `A` / `D` | Differential steering |
| `Space` | Jump |
| `R` | Reset |
| `U` | Toggle random patrol |
| `Tab` | Switch between LQR and PPO + PD |
| `P` | Pause / resume |
| `M` | 0.25x slow motion |
| `L` | Toggle joint load panel (`K`: live/peak, `J`: torque/force) |

## 2. Final Experiment & Replay Data

- `report_and_data/` — Word/PDF report, 0.25x slow-motion comparison video, and `replay_data/` with six paired motion figures, keyframes CSV, and control-cycle logs.
- `frame_replay.html` — Offline interactive frame-by-frame comparison (`Left`/`Right` arrows step frames, `Space` plays/pauses).
- 30 random terrains × 10 routes each, paired across both controllers (300 trials per controller). Original results: **LQR 118 passed**, **PPO + PD 195 passed**.
- `RandomPatrol30/maps/` — 30 MJCF maps; `design.json` records seeds/settings; `run.csv` and `run_tracks.jsonl` store raw outcomes and tracks.
- `quick_check.cmd` — Runs `RandomPatrol30/validate_release.py` (checks record counts and paired replay of map 25 route 8).
- `rerun_30_maps.cmd` — Reruns all 600 trials and saves timestamped CSV/JSONL files under `RandomPatrol30/`.
- `batch_terrain_test.cmd` — Reruns the 400 straight-terrain trials (`BalanceJump/terrain_results.csv`).

## 3. Source Code, Training & Study Archives

- `BalanceJump/control.py` — Legacy LQR controller
- `BalanceJump/summit_policy.py` — Current RL (PPO + PD) policy entry
- `BalanceJump/ppo/pd.py` — 1800 Hz motor PD inner loop
- `BalanceJump/scene.xml` — Shared MuJoCo robot model
- `BalanceJump/summit_study/policy.json` — Deployed policy definition
- `BalanceJump/train_summit.sh` & `BalanceJump/train.sh` — Linux training entry points (see `BalanceJump/SUMMIT.md` and `BalanceJump/TRAINING.md`)
- Retraining requires Linux, PyTorch, and a C++ OpenMP toolchain. `RandomPatrol30/check.py` requires `pandas`.

### Study Archives

- `BalanceJump/summit_study/` — Current angled-curb pass-rate optimization (`SUMMIT.md`)
- `BalanceJump/pass_study/` — Previous pass-rate optimization (`PASS.md`)
- `BalanceJump/stable_study/` — Landing stability study (`STABLE.md`)
- `BalanceJump/reward_study/` — Support & landing reward study (`REWARD.md`)
- `BalanceJump/continuation_study/` — 2,000-round continuation study (`CONTINUATION.md`)
- `BalanceJump/recovery_study/` — Impact recovery study (`RECOVERY.md`)
- `BalanceJump/arena_study/` — 2D arena steering study (`ARENA.md`)

> Simulation results apply to the MuJoCo model only and have not been validated on physical hardware.
