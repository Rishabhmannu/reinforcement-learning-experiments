# RL Portfolio Project — Complete Implementation Plan

## Overview

Restructure the RL learning project into a production-quality portfolio showcasing proper ML engineering practices: modular code, YAML configs, multi-seed training, W&B experiment tracking, hyperparameter tuning (Optuna), statistical evaluation, and publication-quality visualizations.

**Environment:** Python 3.12, PyTorch 2.10, SB3 2.7.1, Gymnasium 1.2.3, conda env `rl-env`
**Hardware:** Apple M4 Pro (CPU for MLP policies, MPS for CNN policies)

---

## Final Directory Structure

```
ReinforcementLearningCourse-main/
├── README.md                           # Project overview, results table, quick start
├── requirements.txt                    # Pinned dependencies
├── .gitignore                          # Updated for new structure
│
├── configs/                            # One YAML per experiment
│   ├── cartpole_ppo.yaml
│   ├── cartpole_dqn.yaml
│   ├── cartpole_a2c.yaml
│   ├── breakout_a2c.yaml
│   ├── breakout_ppo.yaml
│   ├── carracing_ppo.yaml
│   ├── gridnav_ppo_dense.yaml
│   ├── gridnav_ppo_sparse.yaml
│   └── gridnav_ppo_shaped.yaml
│
├── src/                                # Importable Python package
│   ├── __init__.py
│   ├── config.py                       # ExperimentConfig dataclass + YAML loader
│   ├── environments/
│   │   ├── __init__.py
│   │   └── grid_navigation.py          # GridNavigationEnv (8x8 grid, obstacles, 3 reward modes)
│   ├── training/
│   │   ├── __init__.py
│   │   ├── trainer.py                  # Core: env creation, model init, multi-seed training loop
│   │   └── callbacks.py                # WandbCallback + MetricsLogger (CSV)
│   ├── evaluation/
│   │   ├── __init__.py
│   │   └── evaluator.py                # Multi-seed eval, 95% CI, IQM, GIF recording
│   └── visualization/
│       ├── __init__.py
│       └── plots.py                    # Learning curves, box/violin comparisons, HP sensitivity
│
├── scripts/                            # CLI entry points (what user runs in terminal)
│   ├── train.py                        # Train agents from config
│   ├── evaluate.py                     # Evaluate saved models with stats
│   ├── tune.py                         # Optuna HP search
│   └── compare.py                      # Cross-algorithm comparison plots
│
├── notebooks/                          # Presentation-only (load pre-computed results)
│   ├── 01_cartpole_fundamentals.ipynb
│   ├── 02_atari_breakout.ipynb
│   ├── 03_car_racing.ipynb
│   ├── 04_custom_environment.ipynb
│   └── 05_algorithm_comparison.ipynb
│
├── tests/
│   ├── __init__.py
│   └── test_grid_navigation.py         # pytest tests for custom env
│
├── results/                            # Generated outputs (committed to git)
│   ├── figures/                        # PNG plots for README/notebooks
│   ├── metrics/                        # CSV training metrics per experiment
│   └── tuning/                         # Optuna SQLite databases
│
├── models/                             # Saved model zips (.gitignored)
│   └── .gitkeep
│
└── backup_code/                        # Original notebook extracts (.gitignored)
```

---

## File-by-File Specification

### 1. `src/config.py` — Configuration System

**Purpose:** Single source of truth for all experiment parameters. Every script and module imports from here.

**Contains:**
- `ExperimentConfig` dataclass with fields:
  - `experiment_name` (str) — unique name like "cartpole_ppo"
  - `env_id` (str) — Gymnasium env ID or "GridNav-v0"
  - `algorithm` (str) — "PPO", "A2C", "DQN", or "SAC"
  - `total_timesteps` (int) — training budget
  - `n_envs` (int) — parallel environments (1 for DQN, 4-8 for on-policy)
  - `seeds` (list[int]) — e.g. [42, 123, 456, 789, 1024]
  - `device` (str) — "cpu" or "mps"
  - `policy_type` (str) — "MlpPolicy" or "CnnPolicy"
  - `policy_kwargs` (dict) — net_arch, activation_fn, etc.
  - `hyperparams` (dict) — algorithm-specific HPs (lr, gamma, n_steps, etc.)
  - `env_kwargs` (dict) — kwargs passed to custom env constructor
  - `frame_stack` (int) — >1 for Atari
  - `atari_wrapper` (bool) — use make_atari_env
  - `eval_freq` (int), `n_eval_episodes` (int)
  - `early_stop_reward` (Optional[float])
  - `use_wandb` (bool), `wandb_project` (str)
  - `save_dir`, `log_dir`, `figure_dir` (str)
- `load_config(path) -> ExperimentConfig` — reads YAML, returns dataclass
- `config_to_dict(config) -> dict` — flattens for W&B logging

### 2. `src/environments/grid_navigation.py` — Custom Environment

**Purpose:** Replace the trivial ShowerEnv with a visually interesting grid world that demonstrates reward engineering.

**GridNavigationEnv spec:**
- **Grid:** NxN (default 8x8) with randomly placed obstacles
- **Agent:** Starts at random free cell, navigates to randomly placed goal
- **Observation:** Float32 vector of size `4 + grid_size^2`:
  - [agent_row/N, agent_col/N, goal_row/N, goal_col/N, flattened_obstacle_grid]
  - All normalized to [0, 1]
- **Actions:** Discrete(4) — UP=0, RIGHT=1, DOWN=2, LEFT=3
- **Episode:** Terminates on goal reached (terminated=True) or max_steps exceeded (truncated=True)
- **Obstacle collision:** Agent stays in place (no penalty beyond opportunity cost)
- **Reward modes** (the key portfolio differentiator):
  - `"sparse"`: +1 goal reached, 0 otherwise
  - `"dense"`: -manhattan_distance(agent, goal) / (2*N) at each step, +1 on goal
  - `"shaped"`: Potential-based shaping — reward = gamma * phi(s') - phi(s), where phi(s) = -manhattan_distance / (2*N). +1 on goal.
- **Render:** Returns RGB array — white=free, black=obstacle, green=agent, red=goal, blue=trail
- **Constructor args:** `grid_size=8, n_obstacles=10, max_steps=200, reward_mode="dense", render_mode=None`

### 3. `tests/test_grid_navigation.py` — Environment Tests

**Tests (pytest):**
- `test_gymnasium_api_compliance` — check_env passes
- `test_reset_returns_valid_observation` — obs in observation_space, info is dict
- `test_step_returns_correct_format` — 5 values, correct types
- `test_all_actions_valid` — actions 0-3 all work
- `test_episode_terminates` — truncates at max_steps
- `test_reward_modes` — all 3 modes produce finite float rewards
- `test_seed_reproducibility` — same seed = same initial state
- `test_render_rgb_array` — returns (H, W, 3) uint8 array
- `test_goal_reached_terminates` — terminated=True when agent on goal

### 4. `src/training/callbacks.py` — Custom Callbacks

**WandbCallback(BaseCallback):**
- `_on_training_start()` — init wandb run with config
- `_on_step()` — log episode rewards/lengths from Monitor info, plus SB3 logger metrics (loss, entropy, lr, fps)
- `_on_training_end()` — wandb.finish()

**MetricsLogger(BaseCallback):**
- Writes CSV with columns: `timestep, wall_time, ep_reward_mean, ep_reward_std, ep_len_mean, eval_reward_mean, eval_reward_std, learning_rate, entropy_loss, policy_loss, value_loss`
- Writes every `log_freq` steps (default 1000)
- One CSV per seed: `results/metrics/{experiment_name}/seed_{seed}.csv`

### 5. `src/training/trainer.py` — Training Orchestrator

**Trainer class:**
- `__init__(config: ExperimentConfig)` — stores config, validates
- `_validate_config()` — checks algo supports action space (DQN needs Discrete, SAC needs Box), n_envs=1 for DQN
- `make_env(seed, n_envs=None) -> VecEnv` — handles 3 cases:
  1. Atari (atari_wrapper=True): `make_atari_env + VecFrameStack`
  2. GridNav (env_id="GridNav-v0"): `DummyVecEnv([lambda: GridNavigationEnv(**env_kwargs)])`
  3. Standard Gym: `DummyVecEnv` with optional `VecFrameStack`
  - All wrapped with `VecMonitor`
- `make_model(env, seed) -> BaseAlgorithm` — instantiates from ALGORITHMS dict with config HPs
- `_build_callbacks(eval_env, seed) -> CallbackList` — EvalCallback + MetricsLogger + optional WandbCallback + optional StopTrainingOnRewardThreshold
- `_set_seed(seed)` — sets random, np.random, torch.manual_seed
- `train_single_seed(seed) -> dict` — full pipeline for one seed, returns result dict with timing
- `run() -> list[dict]` — iterates over all seeds, prints progress

**ALGORITHMS dict:** `{"PPO": PPO, "A2C": A2C, "DQN": DQN, "SAC": SAC}`

### 6. `scripts/train.py` — Training CLI

**Usage:**
```
python scripts/train.py --config configs/cartpole_ppo.yaml
python scripts/train.py --config configs/cartpole_ppo.yaml --seeds 42 123 --timesteps 50000 --no-wandb
python scripts/train.py --config configs/cartpole_ppo.yaml --device cpu
```

**Argparse args:** `--config` (required), `--seeds` (override), `--timesteps` (override), `--no-wandb` (flag), `--device` (override)

**Flow:** parse args → load_config → apply overrides → Trainer(config).run() → print summary table

### 7. `src/evaluation/evaluator.py` — Statistical Evaluation

**Evaluator class:**
- `__init__(config)` — stores config
- `load_model(seed, best=True)` — loads from `models/{experiment_name}/seed_{seed}/best_model.zip`
- `evaluate_single_seed(seed, n_episodes=100, deterministic=True) -> dict` — runs episodes, returns rewards list
- `evaluate_all_seeds(n_episodes, deterministic) -> pd.DataFrame` — columns: seed, episode, reward, length
- `compute_statistics(df) -> dict` — returns: overall_mean, overall_std, per_seed_means, ci_95, median, iqr_25, iqr_75
- `save_results(df, stats, output_dir)` — saves CSV + JSON summary
- `record_episode(seed, output_path)` — saves GIF using PIL/imageio

### 8. `scripts/evaluate.py` — Evaluation CLI

**Usage:**
```
python scripts/evaluate.py --config configs/cartpole_ppo.yaml --episodes 100
python scripts/evaluate.py --config configs/cartpole_ppo.yaml --record
python scripts/evaluate.py --config configs/cartpole_ppo.yaml --seeds 42 --render
```

### 9. `src/visualization/plots.py` — Visualization Functions

All functions accept optional `ax` parameter and `save_path`. Use seaborn whitegrid style, consistent color palette per algorithm (PPO=blue, A2C=green, DQN=orange, SAC=purple).

**Functions:**
- `plot_learning_curves(metrics_dir, experiment_name, seeds, window=10)` — mean reward vs timesteps, shaded std band across seeds
- `plot_algorithm_comparison(results_dict, env_name, plot_type="box"|"violin"|"bar")` — side-by-side comparison
- `plot_seed_variance(metrics_dir, experiment_name, seeds)` — individual seed curves overlaid, mean bold
- `plot_reward_distribution(episode_rewards_dict, title)` — histogram/KDE of eval episode rewards
- `plot_hyperparameter_sensitivity(hp_name, hp_values, mean_rewards, std_rewards)` — line plot with error bars
- `plot_reward_shaping_comparison(results_dict, env_name)` — learning curves for sparse/dense/shaped
- `create_results_summary_table(all_results) -> pd.DataFrame` — summary table for README

### 10. `scripts/tune.py` — Hyperparameter Tuning CLI

**Usage:**
```
python scripts/tune.py --config configs/cartpole_ppo.yaml --n-trials 50
python scripts/tune.py --config configs/cartpole_ppo.yaml --n-trials 100 --study-name my_study
```

**Contains:**
- `sample_ppo_params(trial)` — Optuna search space for PPO (lr, n_steps, batch_size, n_epochs, gamma, gae_lambda, clip_range, ent_coef, vf_coef, max_grad_norm)
- `sample_dqn_params(trial)` — for DQN (lr, buffer_size, batch_size, gamma, tau, target_update_interval, exploration_fraction, exploration_final_eps)
- `sample_a2c_params(trial)` — for A2C
- `HP_SAMPLERS = {"PPO": sample_ppo_params, ...}`
- `objective(trial, base_config) -> float` — trains with sampled HPs, single seed, reduced timesteps (1/5), returns mean eval reward
- Uses `TPESampler(n_startup_trials=10)` + `MedianPruner`
- Stores results in `sqlite:///results/tuning/{study_name}.db`

### 11. `scripts/compare.py` — Comparison CLI

**Usage:**
```
python scripts/compare.py --configs configs/cartpole_ppo.yaml configs/cartpole_dqn.yaml configs/cartpole_a2c.yaml
python scripts/compare.py --configs configs/gridnav_ppo_dense.yaml configs/gridnav_ppo_sparse.yaml configs/gridnav_ppo_shaped.yaml
```

**Flow:** Load configs → evaluate each → generate box/violin/learning curve comparison plots → print summary table

---

## Config File Specifications

### `configs/cartpole_ppo.yaml`
```yaml
experiment_name: cartpole_ppo
env_id: CartPole-v1
algorithm: PPO
total_timesteps: 100000
n_envs: 4
seeds: [42, 123, 456, 789, 1024]
device: cpu
policy_type: MlpPolicy
policy_kwargs:
  net_arch:
    pi: [64, 64]
    vf: [64, 64]
hyperparams:
  learning_rate: 0.0003
  n_steps: 2048
  batch_size: 64
  n_epochs: 10
  gamma: 0.99
  gae_lambda: 0.95
  clip_range: 0.2
  ent_coef: 0.01
  vf_coef: 0.5
  max_grad_norm: 0.5
eval_freq: 5000
n_eval_episodes: 20
early_stop_reward: 495.0
use_wandb: true
wandb_project: rl-portfolio
```

### `configs/cartpole_dqn.yaml`
- algorithm: DQN, n_envs: 1, total_timesteps: 200000
- HPs: lr=0.001, buffer_size=100000, learning_starts=1000, batch_size=64, gamma=0.99, tau=1.0, target_update_interval=500, exploration_fraction=0.2, exploration_final_eps=0.05

### `configs/cartpole_a2c.yaml`
- algorithm: A2C, n_envs: 4, total_timesteps: 100000
- HPs: lr=0.0007, n_steps=5, gamma=0.99, gae_lambda=0.95, ent_coef=0.01, vf_coef=0.25

### `configs/breakout_a2c.yaml`
- env_id: ALE/Breakout-v5, algorithm: A2C, device: mps, policy_type: CnnPolicy
- total_timesteps: 2000000, n_envs: 8, seeds: [42, 123, 456]
- atari_wrapper: true, frame_stack: 4

### `configs/breakout_ppo.yaml`
- Same env, algorithm: PPO, n_envs: 8, total_timesteps: 2000000

### `configs/carracing_ppo.yaml`
- env_id: CarRacing-v3, algorithm: PPO, device: mps, policy_type: CnnPolicy
- total_timesteps: 1000000, n_envs: 4, seeds: [42, 123, 456]
- frame_stack: 4

### `configs/gridnav_ppo_dense.yaml`
- env_id: GridNav-v0, algorithm: PPO, device: cpu
- total_timesteps: 200000, n_envs: 4, seeds: [42, 123, 456, 789, 1024]
- env_kwargs: {grid_size: 8, n_obstacles: 10, max_steps: 200, reward_mode: dense}

### `configs/gridnav_ppo_sparse.yaml` / `gridnav_ppo_shaped.yaml`
- Same as dense but reward_mode: sparse / shaped

---

## Notebook Specifications (Presentation Only)

### `01_cartpole_fundamentals.ipynb`
1. Intro — CartPole MDP formulation (state/action/reward/transition)
2. Environment exploration — spaces, random baseline
3. PPO results — load learning curve CSV, display plot, explain PPO clipping
4. DQN investigation — why 9.5 reward at 20K steps, show improvement with more steps
5. Callback system — explain EvalCallback, early stopping
6. Custom network arch — compare default [64,64] vs [128,128,128,128]
7. Summary table

### `02_atari_breakout.ipynb`
1. Intro — Atari as RL benchmark
2. Preprocessing pipeline — why frame skip, grayscale, resize, stacking
3. A2C results — learning curve from 2M steps
4. CNN architecture — explain NatureCNN
5. PPO vs A2C comparison plot
6. Analysis — sample efficiency vs wall-clock

### `03_car_racing.ipynb`
1. Intro — continuous control
2. Environment exploration — action dimensions, observations
3. PPO results — learning curve, explain Gaussian policy
4. Variance analysis — why std=298, procedural track generation
5. Results summary

### `04_custom_environment.ipynb`
1. Gymnasium API — the contract (reset, step, render, spaces)
2. GridNavigationEnv design — code walkthrough, design decisions
3. Reward shaping experiment — sparse vs dense vs shaped comparison plot
4. Training results — show PPO learning curves per reward mode
5. Rendered examples — show agent navigating
6. Environment validation — check_env, tests

### `05_algorithm_comparison.ipynb`
1. Experimental setup — table of all experiments
2. CartPole comparison — PPO vs A2C vs DQN, box/violin plots
3. Breakout comparison — A2C vs PPO
4. HP sensitivity — Optuna results visualization
5. Reproducibility — seed variance plots, CI
6. Full results summary table
7. Lessons learned — on-policy vs off-policy, sample efficiency

---

## Commands User Will Run (After I Write All Files)

```bash
# 0. Activate environment and install optuna
conda activate rl-env
pip install optuna

# 1. Run tests
pytest tests/ -v

# 2. Train CartPole experiments (fast, ~5 min each with 5 seeds)
python scripts/train.py --config configs/cartpole_ppo.yaml
python scripts/train.py --config configs/cartpole_dqn.yaml
python scripts/train.py --config configs/cartpole_a2c.yaml

# 3. Train GridNav experiments (medium, ~10 min each)
python scripts/train.py --config configs/gridnav_ppo_dense.yaml
python scripts/train.py --config configs/gridnav_ppo_sparse.yaml
python scripts/train.py --config configs/gridnav_ppo_shaped.yaml

# 4. Train Breakout experiments (slow, ~1-2 hours each)
python scripts/train.py --config configs/breakout_a2c.yaml
python scripts/train.py --config configs/breakout_ppo.yaml

# 5. Train CarRacing (slow, ~1-2 hours)
python scripts/train.py --config configs/carracing_ppo.yaml

# 6. Evaluate all experiments
python scripts/evaluate.py --config configs/cartpole_ppo.yaml --episodes 100
python scripts/evaluate.py --config configs/cartpole_dqn.yaml --episodes 100
python scripts/evaluate.py --config configs/cartpole_a2c.yaml --episodes 100
# ... repeat for all configs

# 7. HP tuning (optional, ~30 min for 50 trials)
python scripts/tune.py --config configs/cartpole_ppo.yaml --n-trials 50

# 8. Generate comparison plots
python scripts/compare.py --configs configs/cartpole_ppo.yaml configs/cartpole_dqn.yaml configs/cartpole_a2c.yaml
python scripts/compare.py --configs configs/gridnav_ppo_dense.yaml configs/gridnav_ppo_sparse.yaml configs/gridnav_ppo_shaped.yaml

# 9. To disable W&B for any command, add --no-wandb
python scripts/train.py --config configs/cartpole_ppo.yaml --no-wandb

# 10. Quick smoke test (2K steps, single seed, no W&B)
python scripts/train.py --config configs/cartpole_ppo.yaml --no-wandb --seeds 42 --timesteps 2000
```

---

## Implementation Sequence

| Step | Files to Create | Depends On | Smoke Test |
|------|----------------|------------|------------|
| 1 | `src/__init__.py`, `src/config.py` | — | Import and load a YAML |
| 2 | `configs/cartpole_ppo.yaml` | Step 1 | `load_config("configs/cartpole_ppo.yaml")` |
| 3 | `src/environments/__init__.py`, `src/environments/grid_navigation.py` | — | `check_env(GridNavigationEnv())` |
| 4 | `tests/__init__.py`, `tests/test_grid_navigation.py` | Step 3 | `pytest tests/ -v` |
| 5 | `src/training/__init__.py`, `src/training/callbacks.py` | Step 1 | Import check |
| 6 | `src/training/trainer.py` | Steps 1,3,5 | Train CartPole 2K steps |
| 7 | `scripts/train.py` | Step 6 | CLI smoke test |
| 8 | `src/evaluation/__init__.py`, `src/evaluation/evaluator.py` | Step 1 | Import check |
| 9 | `scripts/evaluate.py` | Step 8 | — |
| 10 | `src/visualization/__init__.py`, `src/visualization/plots.py` | — | Import check |
| 11 | `scripts/compare.py`, `scripts/tune.py` | Steps 8,10 | — |
| 12 | All remaining config YAMLs | Step 1 | Load each config |
| 13 | All 5 notebooks | Steps 10,8 | Open in VSCode |
| 14 | `README.md`, update `.gitignore`, update `requirements.txt` | — | — |
