"""Publication-quality visualization functions for RL experiments."""

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Consistent style
sns.set_theme(style="whitegrid", font_scale=1.1)
ALGO_COLORS = {"PPO": "#1f77b4", "A2C": "#2ca02c", "DQN": "#ff7f0e", "SAC": "#9467bd"}
REWARD_MODE_COLORS = {"sparse": "#e74c3c", "dense": "#3498db", "shaped": "#2ecc71"}


def _save_or_show(fig: plt.Figure, save_path: Optional[str] = None) -> None:
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved plot → {save_path}")
    plt.close(fig)


def load_training_csv(metrics_dir: str, experiment_name: str, seed: int) -> pd.DataFrame:
    """Load a single seed's training CSV."""
    path = Path(metrics_dir) / experiment_name / f"seed_{seed}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Metrics not found: {path}")
    df = pd.read_csv(path)
    # Drop empty rows
    df = df.dropna(subset=["timestep"])
    df["timestep"] = df["timestep"].astype(int)
    return df


def plot_learning_curves(
    metrics_dir: str,
    experiment_name: str,
    seeds: list[int],
    window: int = 10,
    ax: Optional[plt.Axes] = None,
    save_path: Optional[str] = None,
    color: Optional[str] = None,
    label: Optional[str] = None,
) -> Optional[plt.Axes]:
    """Plot mean reward vs timesteps with shaded std band across seeds.

    Args:
        metrics_dir: Directory containing experiment metrics CSVs.
        experiment_name: Name of the experiment.
        seeds: List of seed values.
        window: Rolling average window size.
        ax: Optional matplotlib axes to plot on.
        save_path: If provided, save figure to this path.
        color: Line color.
        label: Legend label.
    """
    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=(10, 6))

    # Load all seeds
    dfs = []
    for seed in seeds:
        try:
            df = load_training_csv(metrics_dir, experiment_name, seed)
            if "ep_reward_mean" in df.columns:
                df = df[df["ep_reward_mean"] != ""].copy()
                df["ep_reward_mean"] = pd.to_numeric(df["ep_reward_mean"], errors="coerce")
                df = df.dropna(subset=["ep_reward_mean"])
                df["seed"] = seed
                dfs.append(df[["timestep", "ep_reward_mean", "seed"]])
        except FileNotFoundError:
            continue

    if not dfs:
        ax.text(0.5, 0.5, "No data found", transform=ax.transAxes, ha="center")
        if own_fig:
            _save_or_show(fig, save_path)
        return ax

    combined = pd.concat(dfs)

    # Group by timestep and compute stats
    grouped = combined.groupby("timestep")["ep_reward_mean"]
    mean_reward = grouped.mean().rolling(window, min_periods=1).mean()
    std_reward = grouped.std().fillna(0).rolling(window, min_periods=1).mean()

    c = color or ALGO_COLORS.get(experiment_name.split("_")[-1].upper(), "#333")
    lbl = label or experiment_name

    ax.plot(mean_reward.index, mean_reward.values, color=c, label=lbl, linewidth=2)
    ax.fill_between(
        mean_reward.index,
        (mean_reward - std_reward).values,
        (mean_reward + std_reward).values,
        alpha=0.2,
        color=c,
    )

    ax.set_xlabel("Timesteps")
    ax.set_ylabel("Mean Episode Reward")
    ax.set_title(f"Learning Curve — {experiment_name}")
    ax.legend()

    if own_fig:
        _save_or_show(fig, save_path)
    return ax


def plot_algorithm_comparison(
    results_dict: dict[str, pd.DataFrame],
    env_name: str,
    plot_type: str = "box",
    save_path: Optional[str] = None,
) -> None:
    """Side-by-side comparison of algorithm evaluation rewards.

    Args:
        results_dict: {algorithm_name: eval_episodes_df} with 'reward' column.
        env_name: Environment name for title.
        plot_type: "box", "violin", or "bar".
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    all_data = []
    for algo, df in results_dict.items():
        df = df.copy()
        df["algorithm"] = algo
        all_data.append(df)
    combined = pd.concat(all_data)

    palette = {algo: ALGO_COLORS.get(algo, "#333") for algo in results_dict}

    if plot_type == "violin":
        sns.violinplot(data=combined, x="algorithm", y="reward", palette=palette, ax=ax)
    elif plot_type == "bar":
        sns.barplot(data=combined, x="algorithm", y="reward", palette=palette, ax=ax, ci=95)
    else:
        sns.boxplot(data=combined, x="algorithm", y="reward", palette=palette, ax=ax)

    ax.set_title(f"Algorithm Comparison — {env_name}")
    ax.set_xlabel("Algorithm")
    ax.set_ylabel("Episode Reward")

    _save_or_show(fig, save_path)


def plot_seed_variance(
    metrics_dir: str,
    experiment_name: str,
    seeds: list[int],
    save_path: Optional[str] = None,
) -> None:
    """Overlay individual seed learning curves with bold mean."""
    fig, ax = plt.subplots(figsize=(10, 6))

    all_means = {}
    for seed in seeds:
        try:
            df = load_training_csv(metrics_dir, experiment_name, seed)
            df = df[df["ep_reward_mean"] != ""].copy()
            df["ep_reward_mean"] = pd.to_numeric(df["ep_reward_mean"], errors="coerce")
            df = df.dropna(subset=["ep_reward_mean"])
            ax.plot(
                df["timestep"], df["ep_reward_mean"],
                alpha=0.3, linewidth=1, label=f"Seed {seed}"
            )
            for _, row in df.iterrows():
                ts = int(row["timestep"])
                all_means.setdefault(ts, []).append(row["ep_reward_mean"])
        except FileNotFoundError:
            continue

    # Bold mean line
    if all_means:
        ts_sorted = sorted(all_means.keys())
        mean_vals = [np.mean(all_means[ts]) for ts in ts_sorted]
        ax.plot(ts_sorted, mean_vals, color="black", linewidth=2.5, label="Mean")

    ax.set_xlabel("Timesteps")
    ax.set_ylabel("Mean Episode Reward")
    ax.set_title(f"Seed Variance — {experiment_name}")
    ax.legend(fontsize=9)

    _save_or_show(fig, save_path)


def plot_reward_distribution(
    episode_rewards_dict: dict[str, np.ndarray],
    title: str = "Reward Distribution",
    save_path: Optional[str] = None,
) -> None:
    """KDE plot of episode reward distributions."""
    fig, ax = plt.subplots(figsize=(8, 5))

    for name, rewards in episode_rewards_dict.items():
        color = ALGO_COLORS.get(name, None)
        sns.kdeplot(rewards, ax=ax, label=name, color=color, fill=True, alpha=0.3)

    ax.set_xlabel("Episode Reward")
    ax.set_ylabel("Density")
    ax.set_title(title)
    ax.legend()

    _save_or_show(fig, save_path)


def plot_hyperparameter_sensitivity(
    hp_name: str,
    hp_values: list,
    mean_rewards: list[float],
    std_rewards: list[float],
    save_path: Optional[str] = None,
) -> None:
    """Line plot with error bars for HP sensitivity analysis."""
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.errorbar(
        hp_values, mean_rewards, yerr=std_rewards,
        marker="o", capsize=5, linewidth=2, color="#1f77b4"
    )

    ax.set_xlabel(hp_name)
    ax.set_ylabel("Mean Evaluation Reward")
    ax.set_title(f"Hyperparameter Sensitivity — {hp_name}")

    _save_or_show(fig, save_path)


def plot_reward_shaping_comparison(
    metrics_dir: str,
    seeds: list[int],
    experiment_names: dict[str, str] = None,
    window: int = 10,
    save_path: Optional[str] = None,
) -> None:
    """Compare learning curves for sparse/dense/shaped reward modes.

    Args:
        metrics_dir: Directory containing experiment metrics.
        seeds: List of seeds.
        experiment_names: {mode: experiment_name} mapping. Defaults to gridnav names.
    """
    if experiment_names is None:
        experiment_names = {
            "sparse": "gridnav_ppo_sparse",
            "dense": "gridnav_ppo_dense",
            "shaped": "gridnav_ppo_shaped",
        }

    fig, ax = plt.subplots(figsize=(10, 6))

    for mode, exp_name in experiment_names.items():
        plot_learning_curves(
            metrics_dir, exp_name, seeds,
            window=window, ax=ax,
            color=REWARD_MODE_COLORS.get(mode, "#333"),
            label=f"{mode.capitalize()} Reward",
        )

    ax.set_title("Reward Shaping Comparison — GridNavigation")
    ax.legend()

    _save_or_show(fig, save_path)


def create_results_summary_table(all_results: dict[str, dict]) -> pd.DataFrame:
    """Create a summary table from evaluation stats.

    Args:
        all_results: {experiment_name: stats_dict} where stats_dict has
                     keys like 'overall_mean', 'ci_95_lower', etc.

    Returns:
        DataFrame with one row per experiment.
    """
    rows = []
    for exp_name, stats in all_results.items():
        rows.append({
            "Experiment": exp_name,
            "Mean Reward": stats["overall_mean"],
            "Std": stats["overall_std"],
            "95% CI": f"[{stats['ci_95_lower']}, {stats['ci_95_upper']}]",
            "Median": stats["median"],
            "IQM": stats["iqm"],
            "Seeds": stats["n_seeds"],
            "Episodes": stats["n_episodes_total"],
        })
    return pd.DataFrame(rows)
