"""Tests for GridNavigationEnv."""

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from src.environments.grid_navigation import GridNavigationEnv


@pytest.fixture
def env():
    """Create a default GridNavigationEnv."""
    e = GridNavigationEnv(render_mode="rgb_array")
    yield e
    e.close()


class TestGymnasiumCompliance:
    def test_check_env_passes(self):
        """Gymnasium's check_env should find no issues."""
        env = GridNavigationEnv()
        check_env(env, warn=True)
        env.close()


class TestReset:
    def test_returns_valid_observation(self, env):
        obs, info = env.reset(seed=42)
        assert env.observation_space.contains(obs)
        assert isinstance(info, dict)

    def test_agent_and_goal_on_free_cells(self, env):
        obs, info = env.reset(seed=42)
        ar, ac = info["agent_pos"]
        gr, gc = info["goal_pos"]
        assert env._obstacle_grid[ar, ac] == 0
        assert env._obstacle_grid[gr, gc] == 0

    def test_agent_and_goal_different_positions(self, env):
        obs, info = env.reset(seed=42)
        assert info["agent_pos"] != info["goal_pos"]


class TestStep:
    def test_returns_correct_format(self, env):
        env.reset(seed=42)
        obs, reward, terminated, truncated, info = env.step(0)
        assert env.observation_space.contains(obs)
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(info, dict)

    def test_all_actions_valid(self, env):
        env.reset(seed=42)
        for action in range(4):
            obs, reward, terminated, truncated, info = env.step(action)
            assert env.observation_space.contains(obs)
            if terminated or truncated:
                env.reset()

    def test_episode_truncates_at_max_steps(self):
        env = GridNavigationEnv(max_steps=10)
        env.reset(seed=42)
        for _ in range(10):
            _, _, terminated, truncated, _ = env.step(0)
            if terminated:
                break
        else:
            assert truncated
        env.close()


class TestRewardModes:
    @pytest.mark.parametrize("mode", ["sparse", "dense", "shaped"])
    def test_reward_is_finite_float(self, mode):
        env = GridNavigationEnv(reward_mode=mode)
        env.reset(seed=42)
        for _ in range(5):
            _, reward, terminated, truncated, _ = env.step(env.action_space.sample())
            assert isinstance(reward, float)
            assert np.isfinite(reward)
            if terminated or truncated:
                env.reset()
        env.close()

    def test_sparse_gives_zero_or_one(self):
        env = GridNavigationEnv(reward_mode="sparse")
        env.reset(seed=42)
        for _ in range(20):
            _, reward, terminated, truncated, _ = env.step(env.action_space.sample())
            assert reward in (0.0, 1.0)
            if terminated or truncated:
                env.reset()
        env.close()

    def test_dense_negative_when_far(self):
        env = GridNavigationEnv(reward_mode="dense", grid_size=8)
        env.reset(seed=42)
        _, reward, terminated, _, _ = env.step(0)
        if not terminated:
            assert reward <= 0.0
        env.close()


class TestReproducibility:
    def test_same_seed_same_state(self):
        env = GridNavigationEnv()
        obs1, info1 = env.reset(seed=123)
        obs2, info2 = env.reset(seed=123)
        np.testing.assert_array_equal(obs1, obs2)
        assert info1["agent_pos"] == info2["agent_pos"]
        assert info1["goal_pos"] == info2["goal_pos"]
        env.close()


class TestRender:
    def test_rgb_array_shape_and_dtype(self, env):
        env.reset(seed=42)
        img = env.render()
        n = env.grid_size
        cell_size = 32
        assert img.shape == (n * cell_size, n * cell_size, 3)
        assert img.dtype == np.uint8


class TestGoalReached:
    def test_terminated_on_goal(self):
        """Force agent onto goal and verify terminated=True."""
        env = GridNavigationEnv(grid_size=4, n_obstacles=0)
        env.reset(seed=42)
        # Manually place agent next to goal
        env._goal_pos = (0, 1)
        env._agent_pos = (0, 0)
        _, _, terminated, _, info = env.step(1)  # RIGHT
        assert terminated
        assert info["reached_goal"]
        env.close()
