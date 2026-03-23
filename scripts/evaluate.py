"""CLI entry point for evaluating trained RL models.

Usage:
    python scripts/evaluate.py --config configs/cartpole_ppo.yaml --episodes 100
    python scripts/evaluate.py --config configs/cartpole_ppo.yaml --record
    python scripts/evaluate.py --config configs/cartpole_ppo.yaml --seeds 42 --render
    python scripts/evaluate.py --config configs/cartpole_ppo.yaml --seeds 42 --render --render-episodes 3
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gymnasium as gym

from src.config import load_config
from src.evaluation.evaluator import Evaluator, ALGORITHMS


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate trained RL models.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file.")
    parser.add_argument("--episodes", type=int, default=100, help="Episodes per seed (default 100).")
    parser.add_argument("--seeds", type=int, nargs="+", help="Override seeds to evaluate.")
    parser.add_argument("--record", action="store_true", help="Record GIF of one episode per seed.")
    parser.add_argument("--render", action="store_true", help="Live render agent in a window (great for screen recording).")
    parser.add_argument("--render-episodes", type=int, default=3, help="Episodes to render live (default 3).")
    parser.add_argument("--use-final", action="store_true", help="Use final model instead of best.")
    parser.add_argument("--stochastic", action="store_true", help="Use stochastic (sampled) actions instead of deterministic.")
    return parser.parse_args()


def render_live(config, seed, n_episodes=3, best=True):
    """Open a window showing the trained agent playing live.

    For simple envs (CartPole, GridNav): uses render_mode="human" directly.
    For frame-stacked/Atari envs: uses VecEnv pipeline with render_mode="human"
    so the model gets correct observations while the window displays.
    """
    import ale_py  # noqa: F401

    from stable_baselines3.common.env_util import make_atari_env
    from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

    model_name = "best_model" if best else "final_model"
    model_path = Path(config.save_dir) / config.experiment_name / f"seed_{seed}" / model_name
    algo_cls = ALGORITHMS[config.algorithm]
    model = algo_cls.load(str(model_path))

    needs_vec = config.frame_stack > 1 or config.atari_wrapper

    if needs_vec:
        # CNN models need VecEnv + frame stacking for correct obs shape.
        # Pass render_mode="human" to the base env so it opens a window.
        if config.atari_wrapper:
            env = make_atari_env(
                config.env_id, n_envs=1, seed=seed,
                env_kwargs={"render_mode": "human"},
            )
        else:
            env = DummyVecEnv([
                lambda: gym.make(config.env_id, render_mode="human")
            ])
        if config.frame_stack > 1:
            env = VecFrameStack(env, n_stack=config.frame_stack)

        print(f"\n  Rendering {n_episodes} episodes live (close window or Ctrl+C to stop)...")
        print(f"  Tip: Use screen recording to capture this for your portfolio!\n")

        try:
            for ep in range(n_episodes):
                obs = env.reset()
                done = False
                ep_reward = 0.0
                steps = 0

                while not done:
                    action, _ = model.predict(obs, deterministic=True)
                    obs, reward, done_arr, info = env.step(action)
                    ep_reward += float(reward[0])
                    steps += 1
                    done = done_arr[0]
                    time.sleep(0.01)

                print(f"  Episode {ep+1}/{n_episodes}: reward={ep_reward:.1f}, steps={steps}")
        except KeyboardInterrupt:
            print("\n  Stopped by user.")
        finally:
            env.close()

    else:
        # Simple envs (CartPole, GridNav) — use raw gym env
        if config.env_id == "GridNav-v0":
            from src.environments.grid_navigation import GridNavigationEnv
            env = GridNavigationEnv(**config.env_kwargs, render_mode="human")
        else:
            env = gym.make(config.env_id, render_mode="human")

        print(f"\n  Rendering {n_episodes} episodes live (close window or Ctrl+C to stop)...")
        print(f"  Tip: Use screen recording to capture this for your portfolio!\n")

        try:
            for ep in range(n_episodes):
                obs, _ = env.reset(seed=seed + ep)
                done = False
                ep_reward = 0.0
                steps = 0

                while not done:
                    action, _ = model.predict(obs, deterministic=True)
                    obs, reward, terminated, truncated, _ = env.step(int(action))
                    ep_reward += reward
                    steps += 1
                    done = terminated or truncated
                    time.sleep(0.02)

                print(f"  Episode {ep+1}/{n_episodes}: reward={ep_reward:.1f}, steps={steps}")
        except KeyboardInterrupt:
            print("\n  Stopped by user.")
        finally:
            env.close()


def main():
    args = parse_args()
    config = load_config(args.config)

    if args.seeds:
        config.seeds = args.seeds

    best = not args.use_final
    deterministic = not args.stochastic

    # Live render mode — just show the agent playing
    if args.render:
        seed = config.seeds[0]
        print(f"\nLive rendering: {config.experiment_name} (seed {seed})")
        render_live(config, seed, n_episodes=args.render_episodes, best=best)
        return

    evaluator = Evaluator(config)

    print(f"\nEvaluating: {config.experiment_name}")
    print(f"Seeds: {config.seeds} | Episodes/seed: {args.episodes}")
    print(f"Model: {'best' if best else 'final'} | Actions: {'deterministic' if deterministic else 'stochastic'}\n")

    # Run evaluation
    df = evaluator.evaluate_all_seeds(
        n_episodes=args.episodes,
        deterministic=deterministic,
        best=best,
    )
    stats = Evaluator.compute_statistics(df)

    # Print results
    print(f"\n--- Evaluation Results ---")
    print(f"Mean Reward:  {stats['overall_mean']} ± {stats['overall_std']}")
    print(f"95% CI:       [{stats['ci_95_lower']}, {stats['ci_95_upper']}]")
    print(f"Median:       {stats['median']}")
    print(f"IQM:          {stats['iqm']}")
    print(f"IQR:          [{stats['iqr_25']}, {stats['iqr_75']}]")
    print(f"\nPer-seed means:")
    for seed, mean in stats["per_seed_means"].items():
        print(f"  Seed {seed}: {mean}")

    # Save results
    evaluator.save_results(df, stats)

    # Record GIFs
    if args.record:
        print("\nRecording episodes...")
        for seed in config.seeds:
            evaluator.record_episode(seed, best=best)


if __name__ == "__main__":
    main()
