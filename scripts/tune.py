"""CLI for Optuna hyperparameter tuning.

Usage:
    python scripts/tune.py --config configs/cartpole_ppo.yaml --n-trials 50
    python scripts/tune.py --config configs/cartpole_ppo.yaml --n-trials 100 --study-name my_study
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import optuna
from stable_baselines3 import A2C, DQN, PPO, SAC
from stable_baselines3.common.callbacks import EvalCallback, StopTrainingOnRewardThreshold
from stable_baselines3.common.env_util import make_vec_env

from src.config import load_config
from src.training.trainer import Trainer

ALGORITHMS = {"PPO": PPO, "A2C": A2C, "DQN": DQN, "SAC": SAC}


def sample_ppo_params(trial: optuna.Trial) -> dict:
    """Sample PPO hyperparameters."""
    return {
        "learning_rate": trial.suggest_float("learning_rate", 1e-5, 1e-2, log=True),
        "n_steps": trial.suggest_categorical("n_steps", [256, 512, 1024, 2048]),
        "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128, 256]),
        "n_epochs": trial.suggest_int("n_epochs", 3, 20),
        "gamma": trial.suggest_float("gamma", 0.95, 0.999),
        "gae_lambda": trial.suggest_float("gae_lambda", 0.8, 0.99),
        "clip_range": trial.suggest_float("clip_range", 0.1, 0.4),
        "ent_coef": trial.suggest_float("ent_coef", 1e-8, 0.1, log=True),
        "vf_coef": trial.suggest_float("vf_coef", 0.1, 0.9),
        "max_grad_norm": trial.suggest_float("max_grad_norm", 0.3, 1.0),
    }


def sample_dqn_params(trial: optuna.Trial) -> dict:
    """Sample DQN hyperparameters."""
    return {
        "learning_rate": trial.suggest_float("learning_rate", 1e-5, 1e-2, log=True),
        "buffer_size": trial.suggest_categorical("buffer_size", [10000, 50000, 100000]),
        "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128]),
        "gamma": trial.suggest_float("gamma", 0.95, 0.999),
        "tau": trial.suggest_float("tau", 0.5, 1.0),
        "target_update_interval": trial.suggest_int("target_update_interval", 100, 1000),
        "exploration_fraction": trial.suggest_float("exploration_fraction", 0.05, 0.4),
        "exploration_final_eps": trial.suggest_float("exploration_final_eps", 0.01, 0.1),
        "learning_starts": trial.suggest_int("learning_starts", 500, 5000),
    }


def sample_a2c_params(trial: optuna.Trial) -> dict:
    """Sample A2C hyperparameters."""
    return {
        "learning_rate": trial.suggest_float("learning_rate", 1e-5, 1e-2, log=True),
        "n_steps": trial.suggest_categorical("n_steps", [5, 8, 16, 32]),
        "gamma": trial.suggest_float("gamma", 0.95, 0.999),
        "gae_lambda": trial.suggest_float("gae_lambda", 0.8, 0.99),
        "ent_coef": trial.suggest_float("ent_coef", 1e-8, 0.1, log=True),
        "vf_coef": trial.suggest_float("vf_coef", 0.1, 0.9),
        "max_grad_norm": trial.suggest_float("max_grad_norm", 0.3, 1.0),
    }


def sample_sac_params(trial: optuna.Trial) -> dict:
    """Sample SAC hyperparameters."""
    return {
        "learning_rate": trial.suggest_float("learning_rate", 1e-5, 1e-2, log=True),
        "buffer_size": trial.suggest_categorical("buffer_size", [10000, 50000, 100000]),
        "batch_size": trial.suggest_categorical("batch_size", [64, 128, 256]),
        "gamma": trial.suggest_float("gamma", 0.95, 0.999),
        "tau": trial.suggest_float("tau", 0.001, 0.05),
        "learning_starts": trial.suggest_int("learning_starts", 100, 2000),
    }


HP_SAMPLERS = {
    "PPO": sample_ppo_params,
    "A2C": sample_a2c_params,
    "DQN": sample_dqn_params,
    "SAC": sample_sac_params,
}


def objective(trial: optuna.Trial, base_config) -> float:
    """Optuna objective: train with sampled HPs and return mean eval reward."""
    algo = base_config.algorithm
    sampled_hps = HP_SAMPLERS[algo](trial)

    # Create a modified config with sampled HPs
    from dataclasses import replace
    config = replace(
        base_config,
        hyperparams=sampled_hps,
        seeds=[42],  # Single seed for tuning speed
        total_timesteps=base_config.total_timesteps // 5,  # Reduced budget
        use_wandb=False,
    )

    trainer = Trainer(config)
    seed = config.seeds[0]

    try:
        train_env = trainer.make_env(seed)
        eval_env = trainer.make_env(seed + 1000, n_envs=1)
        model = trainer.make_model(train_env, seed)

        # Simple eval callback for pruning
        eval_cb = EvalCallback(
            eval_env,
            eval_freq=max(config.eval_freq // config.n_envs, 1),
            n_eval_episodes=config.n_eval_episodes,
            deterministic=True,
            verbose=0,
        )

        model.learn(total_timesteps=config.total_timesteps, callback=eval_cb)

        # Evaluate final performance
        from stable_baselines3.common.evaluation import evaluate_policy
        mean_reward, _ = evaluate_policy(model, eval_env, n_eval_episodes=20)

        train_env.close()
        eval_env.close()

        return float(mean_reward)

    except Exception as e:
        print(f"  Trial {trial.number} failed: {e}")
        return float("-inf")


def parse_args():
    parser = argparse.ArgumentParser(description="Hyperparameter tuning with Optuna.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    parser.add_argument("--n-trials", type=int, default=50, help="Number of Optuna trials.")
    parser.add_argument("--study-name", type=str, default=None, help="Optuna study name.")
    parser.add_argument("--timeout", type=int, default=None, help="Time limit in seconds.")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)

    study_name = args.study_name or f"tune_{config.experiment_name}"
    storage_dir = Path("results/tuning")
    storage_dir.mkdir(parents=True, exist_ok=True)
    storage = f"sqlite:///{storage_dir / study_name}.db"

    print(f"\nHyperparameter Tuning: {config.experiment_name}")
    print(f"Algorithm: {config.algorithm} | Trials: {args.n_trials}")
    print(f"Training budget per trial: {config.total_timesteps // 5:,} steps")
    print(f"Storage: {storage}\n")

    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(n_startup_trials=10),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=3),
        load_if_exists=True,
    )

    study.optimize(
        lambda trial: objective(trial, config),
        n_trials=args.n_trials,
        timeout=args.timeout,
        show_progress_bar=True,
    )

    # Report results
    print(f"\n--- Tuning Results ---")
    print(f"Best trial: #{study.best_trial.number}")
    print(f"Best reward: {study.best_trial.value:.2f}")
    print(f"Best params:")
    for k, v in study.best_trial.params.items():
        print(f"  {k}: {v}")

    # Save best params as YAML-ready dict
    import json
    best_path = storage_dir / f"{study_name}_best.json"
    with open(best_path, "w") as f:
        json.dump(study.best_trial.params, f, indent=2)
    print(f"\n  Best params saved → {best_path}")


if __name__ == "__main__":
    main()
