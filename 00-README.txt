SeriesLegRobot - Dual-Controller Simulation & Random Patrol Study (Windows x64)

1. Running the Simulation

Extract completely to a local writable directory.
- Double-click `run_arena.cmd` to start in the PPO + PD 2D arena scene (press Tab to switch to LQR).
- `run_lqr.cmd` starts LQR on flat ground.
- `run_ppo_pd.cmd` starts PPO + PD on flat ground.
- `run_report_map25.cmd` opens report map #25 for free driving.
- `run_step_60mm.cmd` opens the 60 mm step curb scenario.
- `run_terrain_compare.cmd` opens the mixed straight terrain comparison.
- Open `frame_replay.html` offline in any browser to inspect frame-by-frame motion comparisons.

Controls:
  W / S       Drive forward / reverse
  A / D       Differential steering
  Space       Jump
  R           Reset
  U           Toggle random patrol
  Tab         Switch between LQR and PPO + PD
  P           Pause / resume
  M           0.25x slow motion
  L           Toggle joint load panel (K: live/peak, J: torque/force)

Interactive simulation uses the bundled Python 3.12 and MuJoCo 4.1.0 runtime and requires an OpenGL driver and Microsoft YaHei fonts on Windows.

2. Final Experiment & Replay Data

- `report_and_data/` contains the Word/PDF report, 0.25x slow-motion comparison video, and `replay_data/` with six paired motion figures, keyframes CSV, and control-cycle logs.
  (Note: binary `.docx`, `.pdf`, `.mp4`, and `.png` files were kept intact with English filenames; regenerate figures/video from `RandomPatrol30/replay` if English rendered media is needed.)
- `frame_replay.html` works offline in any browser (Left/Right arrows step frames, Space plays/pauses).
- 30 random terrains x 10 routes each, paired across both controllers (300 trials per controller).
  Original results: LQR 118 passed, PPO + PD 195 passed.
- `RandomPatrol30/maps/` holds the 30 MJCF maps, `design.json` records seeds/settings, `run.csv` and `run_tracks.jsonl` store raw outcomes and tracks.
- `quick_check.cmd` runs `RandomPatrol30/validate_release.py` (checks record counts and paired replay of map 25 route 8). Note: cross-platform floating-point differences between Linux and Windows may change borderline contact outcomes.
- `rerun_30_maps.cmd` reruns all 600 trials and saves timestamped CSV/JSONL files under `RandomPatrol30/`.
- `batch_terrain_test.cmd` reruns the 400 straight-terrain trials (`BalanceJump/terrain_results.csv`).

3. Source Code, Training & Study Archives

- `BalanceJump/control.py`: Legacy LQR controller
- `BalanceJump/summit_policy.py`: Current RL (PPO + PD) policy entry
- `BalanceJump/ppo/pd.py`: 1800 Hz motor PD inner loop
- `BalanceJump/scene.xml`: Shared MuJoCo robot model
- `BalanceJump/summit_study/policy.json`: Deployed policy definition
- `BalanceJump/train_summit.sh` & `BalanceJump/train.sh`: Linux training entry points (see `SUMMIT.md` and `TRAINING.md`)
- Retraining requires Linux, PyTorch, and a C++ OpenMP toolchain. `RandomPatrol30/check.py` requires `pandas`.

Arena Hotkeys:
  6 / 7 / 8 / 9 / 0  Gravel Trench, Cross Ridges, Split Paving, Staggered Plateaus, Composite Hills
  F4                 Rotate 80 current validation maps (SUMMIT)
  F5 / F6            Rotate previous round validation maps (PASS / STABLE)
  F7 / F8 / F9       Earlier validation map sets
  Y                  Rotate initial 10 held-out maps (ARENA)
  O                  Toggle 3-point patrol vs 4-point arena task
  I                  Cycle route index
  Enter              Run paired LQR vs PPO + PD comparison
  Z                  Switch between straight tracks (1-5) and 2D arenas (6-0)
  G                  Generate new random map seed

Study Archives:
- `BalanceJump/summit_study/`       Current angled-curb pass-rate optimization (see `SUMMIT.md`)
- `BalanceJump/pass_study/`         Previous pass-rate optimization (see `PASS.md`)
- `BalanceJump/stable_study/`       Landing stability study (see `STABLE.md`)
- `BalanceJump/reward_study/`       Support & landing reward study (see `REWARD.md`)
- `BalanceJump/continuation_study/` 2,000-round continuation study (see `CONTINUATION.md`)
- `BalanceJump/recovery_study/`     Impact recovery study (see `RECOVERY.md`)
- `BalanceJump/arena_study/`        2D arena steering study (see `ARENA.md`)

Bundled Runtime:
- Python 3.12.10, mujoco 4.1.0, numpy 2.5.5, pillow 13.0.0, PyOpenGL 4.0.0, glfw 2.11.1, websockets 17.4
- License files are in `runtime/LICENSE.txt` and `runtime/Lib/site-packages/*.dist-info`.

Note: Simulation results apply to the MuJoCo model only and have not been validated on physical hardware.
