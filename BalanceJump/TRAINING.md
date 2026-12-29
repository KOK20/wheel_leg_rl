# SeriesLegRobot - Reinforcement Learning Training

For the latest stages see [SUMMIT.md](SUMMIT.md), [PASS.md](PASS.md), [STABLE.md](STABLE.md), [REWARD.md](REWARD.md), [CONTINUATION.md](CONTINUATION.md), [RECOVERY.md](RECOVERY.md), and [ARENA.md](ARENA.md).

In a Linux training environment with Python 3.12, NumPy, MuJoCo 4.1, PyTorch, g++, and OpenMP, enter `BalanceJump` and run `bash train.sh --help`. The bundled Windows `runtime/` is for simulation and replay only.

## Staged Training Entry Points (`train.sh`)

| Command | Purpose | Key Sources | Output |
|---|---|---|---|
| `bash train.sh base` | Balance, drive, initial jump & curb from scratch | `training/base/train.py`, `env.cpp` | `training/base/runs/fresh_*/` |
| `bash train.sh level` | Impact samples, 3-frame classifier, brace/tuck/rise & roll | `training/level/collect.py`, `fit_gate.py`, `learn.py`, `roll.cpp` | `training/level/retrain.*/` |
| `bash train.sh jump` | Crouch, extend, landing cushion & reverse jump | `training/jump/train_jump.py`, `jump.cpp` | `training/jump/ppo_jump.*/` |
| `bash train.sh pd` | Jump & fast-roll residual nets inside PD loop | `train_pd.py`, `pd_jump.cpp`, `pd_starts.py` | `runs/pd_*/jump/`, `runs/pd_*/roll/` |
| `bash train.sh turn` | Drive turn, pivot spin & brake inside PD loop | `train_turn.py`, `turn.cpp` | `turn_training.*/` |
| `bash train.sh terrain` | Heading hold, impact diff, roll & drop cushion | `train_terrain.py`, `terrain_env.cpp`, `terrain_impacts.py` | `terrain_training.*/` |
| `bash train.sh arena` | Differential PPO fine-tuning on 5 2D arenas | `train_arena.py`, `arena_env.cpp` | `arena_study/` |
| `bash train.sh recovery` | Impact response, selector & landing stability | `train_recovery.py`, `recovery_env.cpp` | `recovery_study/` |

## Multi-Terrain PPO Continuation

`bash train.sh terrain` runs four clipped-PPO jobs (144 parallel envs, 36 policy steps per rollout) while freezing base drive/jump/curb nets:

| Subdir | Description | Iters | Selected | Deployed |
|---|---|---:|---:|---|
| `h` | Heading recovery from `turn.npz` | 500 | 150 | `ppo/heading.npz` |
| `d` | Drop cushion on 23–65 mm drops | 400 | 300 | `ppo/descent.npz` |
| `i` | Impact/brace/tuck yaw control from `h@150` | 400 | 400 | `ppo/contact.npz` |
| `r` | Roll-over hip/knee/wheel refinement | 400 | 200 | `ppo/roller.npz` |

Deployed weights reside in `ppo/` and training scripts write candidates to separate output folders so deployed weights are never overwritten automatically. Validate candidates using `verify_pd.py`, `verify_turn.py`, `verify_switch.py`, and `verify_terrain.py` before deployment.

`training/sources.csv` logs the original server relative paths and merged repository paths.
