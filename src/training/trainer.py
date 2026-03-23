"""Training orchestrator — environment creation, model setup, multi-seed loop."""

import random
import time
from pathlib import Path

import ale_py  # noqa: F401 — registers ALE/Atari envs with gymnasium
import numpy as np
import torch
from stable_baselines3 import A2C, DQN, PPO, SAC
from stable_baselines3.common.callbacks import CallbackList, EvalCallback
from stable_baselines3.common.env_util import make_atari_env, make_vec_env
from stable_baselines3.common.vec_env import (
    DummyVecEnv,
    VecFrameStack,
    VecMonitor,
)

from src.config import ExperimentConfig, config_to_dict
from src.environments.grid_navigation import GridNavigationEnv
from src.training.callbacks import MetricsLogger, WandbCallback

ALGORITHMS = {
    "PPO": PPO,
    "A2C": A2C,
    "DQN": DQN,
    "SAC": SAC,
}


class Trainer:
    """Orchestrates RL training from an ExperimentConfig.

    Handles environment creation, model instantiation, callback setup,
    and multi-seed training loop.
    """

    def __init__(self, config: ExperimentConfig):
        self.config = config
        self._validate_config()

    def _validate_config(self) -> None:
        if self.config.algorithm not in ALGORITHMS:
            raise ValueError(
                f"Unknown algorithm '{self.config.algorithm}'. "
                f"Choose from: {list(ALGORITHMS.keys())}"
            )
        # DQN requires single env
        if self.config.algorithm == "DQN" and self.config.n_envs > 1:
            raise ValueError("DQN does not support multiple environments (n_envs must be 1).")

    def make_env(self, seed: int, n_envs: int = None):
        """Create vectorized environment based on config."""
        n_envs = n_envs or self.config.n_envs
        cfg = self.config

        if cfg.atari_wrapper:
            # Atari: use SB3's make_atari_env
            env = make_atari_env(cfg.env_id, n_envs=n_envs, seed=seed)
            if cfg.frame_stack > 1:
                env = VecFrameStack(env, n_stack=cfg.frame_stack)
            return env

        if cfg.env_id == "GridNav-v0":
            # Custom environment
            def _make_gridnav():
                return GridNavigationEnv(**cfg.env_kwargs)

            env = DummyVecEnv([_make_gridnav for _ in range(n_envs)])
            env = VecMonitor(env)
            env.seed(seed)
            return env

        # Standard Gymnasium env
        env = make_vec_env(
            cfg.env_id,
            n_envs=n_envs,
            seed=seed,
            env_kwargs=cfg.env_kwargs if cfg.env_kwargs else None,
        )
        if cfg.frame_stack > 1:
            env = VecFrameStack(env, n_stack=cfg.frame_stack)
        return env

    def make_model(self, env, seed: int):
        """Instantiate the RL algorithm with config hyperparameters."""
        algo_cls = ALGORITHMS[self.config.algorithm]

        # Build policy kwargs
        policy_kwargs = dict(self.config.policy_kwargs) if self.config.policy_kwargs else {}
        if "activation_fn" in policy_kwargs:
            # Convert string to torch activation
            activation_map = {
                "ReLU": torch.nn.ReLU,
                "Tanh": torch.nn.Tanh,
                "ELU": torch.nn.ELU,
            }
            policy_kwargs["activation_fn"] = activation_map.get(
                policy_kwargs["activation_fn"], torch.nn.ReLU
            )

        model = algo_cls(
            policy=self.config.policy_type,
            env=env,
            seed=seed,
            device=self.config.device,
            verbose=0,
            policy_kwargs=policy_kwargs if policy_kwargs else None,
            **self.config.hyperparams,
        )
        return model

    def _build_callbacks(self, eval_env, seed: int) -> CallbackList:
        """Build callback list for a training run."""
        callbacks = []

        # Eval callback — saves best model
        save_path = Path(self.config.save_dir) / self.config.experiment_name / f"seed_{seed}"
        save_path.mkdir(parents=True, exist_ok=True)

        eval_cb = EvalCallback(
            eval_env,
            best_model_save_path=str(save_path),
            log_path=str(save_path),
            eval_freq=max(self.config.eval_freq // self.config.n_envs, 1),
            n_eval_episodes=self.config.n_eval_episodes,
            deterministic=True,
            verbose=0,
        )
        callbacks.append(eval_cb)

        # CSV metrics logger
        metrics_cb = MetricsLogger(
            log_dir=self.config.log_dir,
            experiment_name=self.config.experiment_name,
            seed=seed,
            log_freq=max(1000, self.config.eval_freq // 5),
        )
        callbacks.append(metrics_cb)

        # W&B callback (optional)
        if self.config.use_wandb:
            wandb_cb = WandbCallback(
                config_dict=config_to_dict(self.config),
                project=self.config.wandb_project,
                entity=self.config.wandb_entity,
                run_name=f"{self.config.experiment_name}_seed{seed}",
            )
            callbacks.append(wandb_cb)

        return CallbackList(callbacks)

    @staticmethod
    def _set_seed(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.backends.mps.is_available():
            torch.mps.manual_seed(seed)

    def train_single_seed(self, seed: int) -> dict:
        """Run full training pipeline for a single seed."""
        self._set_seed(seed)

        # Create train and eval environments
        train_env = self.make_env(seed)
        eval_env = self.make_env(seed + 1000, n_envs=1)

        # Create model and callbacks
        model = self.make_model(train_env, seed)
        callbacks = self._build_callbacks(eval_env, seed)

        # Train
        t0 = time.time()
        model.learn(
            total_timesteps=self.config.total_timesteps,
            callback=callbacks,
            progress_bar=True,
        )
        elapsed = time.time() - t0

        # Save final model
        final_path = (
            Path(self.config.save_dir)
            / self.config.experiment_name
            / f"seed_{seed}"
            / "final_model"
        )
        model.save(str(final_path))

        # Cleanup
        train_env.close()
        eval_env.close()

        return {
            "seed": seed,
            "elapsed_seconds": round(elapsed, 1),
            "model_path": str(final_path),
        }

    def run(self) -> list[dict]:
        """Train across all seeds. Returns list of result dicts."""
        results = []
        total_seeds = len(self.config.seeds)

        print(f"\n{'='*60}")
        print(f"Experiment: {self.config.experiment_name}")
        print(f"Algorithm:  {self.config.algorithm} | Env: {self.config.env_id}")
        print(f"Timesteps:  {self.config.total_timesteps:,} | Seeds: {self.config.seeds}")
        print(f"Device:     {self.config.device}")
        print(f"W&B:        {'enabled' if self.config.use_wandb else 'disabled'}")
        print(f"{'='*60}\n")

        for i, seed in enumerate(self.config.seeds, 1):
            print(f"[{i}/{total_seeds}] Training seed {seed}...")
            result = self.train_single_seed(seed)
            results.append(result)
            print(f"  Done in {result['elapsed_seconds']}s — saved to {result['model_path']}")

        # Summary
        times = [r["elapsed_seconds"] for r in results]
        print(f"\nAll seeds complete. Total time: {sum(times):.0f}s "
              f"(avg {np.mean(times):.0f}s per seed)")

        return results
