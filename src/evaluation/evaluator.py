"""Multi-seed model evaluation with statistical analysis and GIF recording."""

import json
from pathlib import Path
from typing import Optional

import ale_py  # noqa: F401 — registers ALE/Atari envs with gymnasium
import gymnasium as gym
import numpy as np
import pandas as pd
from stable_baselines3 import A2C, DQN, PPO, SAC
from stable_baselines3.common.env_util import make_atari_env
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

from src.config import ExperimentConfig
from src.environments.grid_navigation import GridNavigationEnv

ALGORITHMS = {"PPO": PPO, "A2C": A2C, "DQN": DQN, "SAC": SAC}


class Evaluator:
    """Evaluate trained models across seeds with statistical analysis."""

    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.models_dir = Path(config.save_dir) / config.experiment_name

    def load_model(self, seed: int, best: bool = True):
        """Load a trained model for a given seed."""
        model_name = "best_model" if best else "final_model"
        model_path = self.models_dir / f"seed_{seed}" / model_name
        algo_cls = ALGORITHMS[self.config.algorithm]
        return algo_cls.load(str(model_path))

    def _make_eval_env(self):
        """Create a single evaluation environment."""
        cfg = self.config

        if cfg.atari_wrapper:
            env = make_atari_env(cfg.env_id, n_envs=1, seed=0)
            if cfg.frame_stack > 1:
                env = VecFrameStack(env, n_stack=cfg.frame_stack)
            return env

        if cfg.env_id == "GridNav-v0":
            return DummyVecEnv([lambda: GridNavigationEnv(**cfg.env_kwargs)])

        env = DummyVecEnv([lambda: gym.make(cfg.env_id)])
        if cfg.frame_stack > 1:
            env = VecFrameStack(env, n_stack=cfg.frame_stack)
        return env

    def evaluate_single_seed(
        self,
        seed: int,
        n_episodes: int = 100,
        deterministic: bool = True,
        best: bool = True,
    ) -> list[dict]:
        """Run evaluation episodes for one seed. Returns list of episode dicts.

        Mirrors SB3's evaluate_policy logic:
        - For Monitor-wrapped envs (Atari): only count true episode endings
          (info["episode"] present), not per-life dones from EpisodicLifeEnv.
        - For other envs: count every done as an episode.
        """
        model = self.load_model(seed, best=best)
        env = self._make_eval_env()
        episodes = []

        obs = env.reset()
        ep_reward = 0.0
        ep_length = 0

        while len(episodes) < n_episodes:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, reward, done, info = env.step(action)
            ep_reward += float(reward[0])
            ep_length += 1

            if done[0]:
                # Atari EpisodicLifeEnv sends done on each life loss, but
                # the true episode only ends when info["episode"] appears
                # (game over, all lives lost).  Accumulate across lives.
                if "episode" in info[0]:
                    # True episode end — use Monitor's accumulated reward
                    episodes.append({
                        "seed": seed,
                        "episode": len(episodes),
                        "reward": round(float(info[0]["episode"]["r"]), 2),
                        "length": int(info[0]["episode"]["l"]),
                    })
                    ep_reward = 0.0
                    ep_length = 0
                elif not self.config.atari_wrapper:
                    # Non-Atari: every done is a real episode end
                    episodes.append({
                        "seed": seed,
                        "episode": len(episodes),
                        "reward": ep_reward,
                        "length": ep_length,
                    })
                    ep_reward = 0.0
                    ep_length = 0
                # For Atari per-life dones without info["episode"]:
                # just reset counters and keep going (VecEnv auto-resets)

        env.close()
        return episodes

    def evaluate_all_seeds(
        self,
        n_episodes: int = 100,
        deterministic: bool = True,
        best: bool = True,
    ) -> pd.DataFrame:
        """Evaluate all seeds and return combined DataFrame."""
        all_episodes = []
        for seed in self.config.seeds:
            print(f"  Evaluating seed {seed}...")
            episodes = self.evaluate_single_seed(seed, n_episodes, deterministic, best)
            all_episodes.extend(episodes)
        return pd.DataFrame(all_episodes)

    @staticmethod
    def compute_statistics(df: pd.DataFrame) -> dict:
        """Compute evaluation statistics from episode DataFrame."""
        rewards = df["reward"].values
        per_seed = df.groupby("seed")["reward"].mean()

        # 95% confidence interval using seed means
        seed_means = per_seed.values
        n = len(seed_means)
        mean = np.mean(seed_means)
        se = np.std(seed_means, ddof=1) / np.sqrt(n) if n > 1 else 0.0

        # IQM: interquartile mean (drop top/bottom 25% of episode rewards)
        sorted_rewards = np.sort(rewards)
        q1_idx = len(sorted_rewards) // 4
        q3_idx = 3 * len(sorted_rewards) // 4
        iqm = np.mean(sorted_rewards[q1_idx:q3_idx]) if q3_idx > q1_idx else mean

        return {
            "overall_mean": round(float(mean), 2),
            "overall_std": round(float(np.std(rewards)), 2),
            "ci_95_lower": round(float(mean - 1.96 * se), 2),
            "ci_95_upper": round(float(mean + 1.96 * se), 2),
            "median": round(float(np.median(rewards)), 2),
            "iqm": round(float(iqm), 2),
            "iqr_25": round(float(np.percentile(rewards, 25)), 2),
            "iqr_75": round(float(np.percentile(rewards, 75)), 2),
            "per_seed_means": {int(k): round(float(v), 2) for k, v in per_seed.items()},
            "n_episodes_total": len(rewards),
            "n_seeds": n,
        }

    def save_results(
        self, df: pd.DataFrame, stats: dict, output_dir: Optional[str] = None
    ) -> None:
        """Save evaluation CSV and JSON summary."""
        out = Path(output_dir or self.config.log_dir) / self.config.experiment_name
        out.mkdir(parents=True, exist_ok=True)

        df.to_csv(out / "eval_episodes.csv", index=False)
        with open(out / "eval_summary.json", "w") as f:
            json.dump(stats, f, indent=2)
        print(f"  Saved results to {out}/")

    def record_episode(
        self,
        seed: int,
        output_path: Optional[str] = None,
        best: bool = True,
    ) -> str:
        """Record a single episode as a GIF. Returns path to saved file."""
        import imageio.v3 as iio

        cfg = self.config
        model = self.load_model(seed, best=best)

        # Create render-capable env
        if cfg.env_id == "GridNav-v0":
            env = GridNavigationEnv(**cfg.env_kwargs, render_mode="rgb_array")
        else:
            env = gym.make(cfg.env_id, render_mode="rgb_array")

        obs, _ = env.reset(seed=seed)
        frames = [env.render()]
        done = False

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, _ = env.step(int(action))
            frames.append(env.render())
            done = terminated or truncated

        env.close()

        # Save GIF
        if output_path is None:
            out_dir = Path(self.config.figure_dir) / self.config.experiment_name
            out_dir.mkdir(parents=True, exist_ok=True)
            output_path = str(out_dir / f"episode_seed{seed}.gif")

        iio.imwrite(output_path, frames, duration=50, loop=0)
        print(f"  Recorded episode → {output_path}")
        return output_path
