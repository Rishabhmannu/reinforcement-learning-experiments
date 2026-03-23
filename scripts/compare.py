"""CLI for comparing multiple experiments with visualization.

Usage:
    python scripts/compare.py --configs configs/cartpole_ppo.yaml configs/cartpole_dqn.yaml configs/cartpole_a2c.yaml
    python scripts/compare.py --configs configs/gridnav_ppo_dense.yaml configs/gridnav_ppo_sparse.yaml configs/gridnav_ppo_shaped.yaml
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.config import load_config
from src.evaluation.evaluator import Evaluator
from src.visualization.plots import (
    create_results_summary_table,
    plot_algorithm_comparison,
    plot_learning_curves,
    plot_seed_variance,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Compare RL experiments.")
    parser.add_argument(
        "--configs", type=str, nargs="+", required=True,
        help="Paths to YAML config files to compare."
    )
    parser.add_argument("--episodes", type=int, default=100, help="Eval episodes per seed.")
    parser.add_argument("--plot-type", choices=["box", "violin", "bar"], default="box")
    parser.add_argument("--no-eval", action="store_true", help="Skip evaluation, only plot training curves.")
    return parser.parse_args()


def main():
    args = parse_args()
    configs = [load_config(p) for p in args.configs]

    env_name = configs[0].env_id
    safe_env_name = env_name.replace("/", "_")  # ALE/Breakout-v5 → ALE_Breakout-v5
    fig_dir = Path(configs[0].figure_dir) / "comparisons"
    fig_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nComparing {len(configs)} experiments on {env_name}")
    print(f"Experiments: {[c.experiment_name for c in configs]}\n")

    # --- Learning curves ---
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 6))
    for cfg in configs:
        algo = cfg.algorithm
        plot_learning_curves(
            metrics_dir=cfg.log_dir,
            experiment_name=cfg.experiment_name,
            seeds=cfg.seeds,
            ax=ax,
            label=f"{cfg.algorithm} ({cfg.experiment_name})",
        )
    ax.set_title(f"Learning Curves — {env_name}")
    ax.legend()
    save_path = str(fig_dir / f"{safe_env_name}_learning_curves.png")
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved learning curves → {save_path}")

    # --- Seed variance per experiment ---
    for cfg in configs:
        plot_seed_variance(
            metrics_dir=cfg.log_dir,
            experiment_name=cfg.experiment_name,
            seeds=cfg.seeds,
            save_path=str(fig_dir / f"{cfg.experiment_name}_seed_variance.png"),
        )

    if args.no_eval:
        print("\nSkipping evaluation (--no-eval). Done.")
        return

    # --- Evaluation comparison ---
    eval_results = {}
    all_stats = {}

    for cfg in configs:
        print(f"\nEvaluating {cfg.experiment_name}...")
        evaluator = Evaluator(cfg)
        df = evaluator.evaluate_all_seeds(n_episodes=args.episodes)
        stats = Evaluator.compute_statistics(df)
        eval_results[cfg.algorithm] = df
        all_stats[cfg.experiment_name] = stats

    # Algorithm comparison plot
    plot_algorithm_comparison(
        eval_results, env_name,
        plot_type=args.plot_type,
        save_path=str(fig_dir / f"{safe_env_name}_comparison_{args.plot_type}.png"),
    )

    # Summary table
    summary_df = create_results_summary_table(all_stats)
    print(f"\n{summary_df.to_string(index=False)}")
    summary_df.to_csv(fig_dir / f"{safe_env_name}_summary.csv", index=False)
    print(f"\n  Saved summary → {fig_dir / f'{safe_env_name}_summary.csv'}")


if __name__ == "__main__":
    main()
