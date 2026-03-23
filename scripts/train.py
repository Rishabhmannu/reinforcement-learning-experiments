"""CLI entry point for training RL agents from config files.

Usage:
    python scripts/train.py --config configs/cartpole_ppo.yaml
    python scripts/train.py --config configs/cartpole_ppo.yaml --no-wandb --seeds 42 --timesteps 2000
    python scripts/train.py --config configs/cartpole_ppo.yaml --device cpu
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.training.trainer import Trainer


def parse_args():
    parser = argparse.ArgumentParser(description="Train RL agent from config.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file.")
    parser.add_argument("--seeds", type=int, nargs="+", help="Override seeds from config.")
    parser.add_argument("--timesteps", type=int, help="Override total_timesteps from config.")
    parser.add_argument("--device", type=str, help="Override device (cpu/mps).")
    parser.add_argument("--no-wandb", action="store_true", help="Disable W&B logging.")
    return parser.parse_args()


def main():
    args = parse_args()

    # Load config
    config = load_config(args.config)

    # Apply CLI overrides
    if args.seeds:
        config.seeds = args.seeds
    if args.timesteps:
        config.total_timesteps = args.timesteps
    if args.device:
        config.device = args.device
    if args.no_wandb:
        config.use_wandb = False

    # Train
    trainer = Trainer(config)
    results = trainer.run()

    # Print summary
    print("\n--- Summary ---")
    for r in results:
        print(f"  Seed {r['seed']}: {r['elapsed_seconds']}s → {r['model_path']}")


if __name__ == "__main__":
    main()
