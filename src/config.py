"""Experiment configuration loading and validation."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml


@dataclass
class ExperimentConfig:
    """Complete specification of an RL experiment."""

    # Identifiers
    experiment_name: str
    env_id: str
    algorithm: str  # "PPO", "A2C", "DQN", "SAC"

    # Training
    total_timesteps: int
    n_envs: int
    seeds: list[int]
    device: str  # "cpu" or "mps"

    # Algorithm hyperparameters (passed to SB3 constructor)
    hyperparams: dict = field(default_factory=dict)

    # Policy
    policy_type: str = "MlpPolicy"
    policy_kwargs: dict = field(default_factory=dict)

    # Environment kwargs (for custom envs)
    env_kwargs: dict = field(default_factory=dict)

    # Environment wrappers
    frame_stack: int = 1
    atari_wrapper: bool = False

    # Evaluation during training
    eval_freq: int = 10000
    n_eval_episodes: int = 20

    # Callbacks
    early_stop_reward: Optional[float] = None

    # Logging
    use_wandb: bool = True
    wandb_project: str = "rl-portfolio"
    wandb_entity: Optional[str] = None

    # Paths
    save_dir: str = "models"
    log_dir: str = "results/metrics"
    figure_dir: str = "results/figures"


def load_config(config_path: str | Path) -> ExperimentConfig:
    """Load experiment config from YAML file."""
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    with open(config_path) as f:
        raw = yaml.safe_load(f)

    return ExperimentConfig(**raw)


def config_to_dict(config: ExperimentConfig) -> dict:
    """Flatten config to dict for W&B logging."""
    flat = {}
    for k, v in vars(config).items():
        if isinstance(v, dict):
            for sub_k, sub_v in v.items():
                flat[f"{k}.{sub_k}"] = sub_v
        else:
            flat[k] = v
    return flat
