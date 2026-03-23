"""Custom training callbacks for logging and experiment tracking."""

import csv
import time
from pathlib import Path
from typing import Optional

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


class MetricsLogger(BaseCallback):
    """Log training metrics to CSV for offline analysis.

    Tracks episode rewards directly from VecMonitor info dicts (reliable),
    and captures training loss metrics from SB3's logger when available.

    Creates one CSV per seed at:
        {log_dir}/{experiment_name}/seed_{seed}.csv
    """

    def __init__(
        self,
        log_dir: str,
        experiment_name: str,
        seed: int,
        log_freq: int = 1000,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.log_freq = log_freq
        self.seed = seed

        self.output_dir = Path(log_dir) / experiment_name
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.output_dir / f"seed_{seed}.csv"

        self._start_time: Optional[float] = None
        self._csv_file = None
        self._writer = None
        self._columns = [
            "timestep",
            "wall_time",
            "ep_reward_mean",
            "ep_reward_std",
            "ep_len_mean",
            "learning_rate",
            "entropy_loss",
            "policy_loss",
            "value_loss",
        ]
        # Buffer to collect episode rewards between log intervals
        self._episode_rewards: list[float] = []
        self._episode_lengths: list[int] = []
        # Cache latest training loss values (they only appear briefly)
        self._latest_train_metrics: dict = {}

    def _on_training_start(self) -> None:
        self._start_time = time.time()
        self._csv_file = open(self.csv_path, "w", newline="")
        self._writer = csv.DictWriter(self._csv_file, fieldnames=self._columns)
        self._writer.writeheader()

    def _on_step(self) -> bool:
        # Collect episode completions from Monitor wrapper info
        infos = self.locals.get("infos", [])
        for info in infos:
            if "episode" in info:
                self._episode_rewards.append(info["episode"]["r"])
                self._episode_lengths.append(info["episode"]["l"])

        # Cache any training metrics that appear in SB3's logger
        if hasattr(self.logger, "name_to_value"):
            train_mapping = {
                "train/learning_rate": "learning_rate",
                "train/entropy_loss": "entropy_loss",
                "train/policy_gradient_loss": "policy_loss",
                "train/value_loss": "value_loss",
            }
            for sb3_key, csv_key in train_mapping.items():
                if sb3_key in self.logger.name_to_value:
                    self._latest_train_metrics[csv_key] = round(
                        float(self.logger.name_to_value[sb3_key]), 6
                    )

        if self.num_timesteps % self.log_freq != 0:
            return True

        # Build CSV row
        row = {col: "" for col in self._columns}
        row["timestep"] = self.num_timesteps
        row["wall_time"] = round(time.time() - self._start_time, 2)

        # Episode reward stats from collected completions
        if self._episode_rewards:
            row["ep_reward_mean"] = round(float(np.mean(self._episode_rewards)), 2)
            row["ep_reward_std"] = round(float(np.std(self._episode_rewards)), 2)
            row["ep_len_mean"] = round(float(np.mean(self._episode_lengths)), 2)
            self._episode_rewards.clear()
            self._episode_lengths.clear()

        # Training loss metrics (use cached values)
        for key, value in self._latest_train_metrics.items():
            row[key] = value

        self._writer.writerow(row)
        self._csv_file.flush()
        return True

    def _on_training_end(self) -> None:
        if self._csv_file is not None:
            self._csv_file.close()

    def __del__(self):
        if hasattr(self, "_csv_file") and self._csv_file is not None:
            try:
                self._csv_file.close()
            except Exception:
                pass


class WandbCallback(BaseCallback):
    """Log training metrics to Weights & Biases.

    Initializes a W&B run on training start and logs metrics each step.
    """

    def __init__(
        self,
        config_dict: dict,
        project: str = "rl-portfolio",
        entity: Optional[str] = None,
        run_name: Optional[str] = None,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.config_dict = config_dict
        self.project = project
        self.entity = entity
        self.run_name = run_name
        self._run = None

    def _on_training_start(self) -> None:
        import wandb

        self._run = wandb.init(
            project=self.project,
            entity=self.entity,
            name=self.run_name,
            config=self.config_dict,
            reinit=True,
        )

    def _on_step(self) -> bool:
        import wandb

        if not hasattr(self.logger, "name_to_value"):
            return True

        log_dict = {}
        for key, value in self.logger.name_to_value.items():
            # Clean up SB3 key names for W&B
            clean_key = key.replace("/", "_")
            log_dict[clean_key] = value

        if log_dict:
            wandb.log(log_dict, step=self.num_timesteps)

        return True

    def _on_training_end(self) -> None:
        import wandb

        if self._run is not None:
            wandb.finish()
