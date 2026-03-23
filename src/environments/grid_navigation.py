"""GridNavigationEnv — Custom grid world with configurable reward shaping."""

from typing import Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class GridNavigationEnv(gym.Env):
    """8x8 grid navigation with obstacles and three reward modes.

    The agent must navigate from a random start to a random goal,
    avoiding obstacles. Demonstrates reward engineering by offering
    three reward modes: sparse, dense, and potential-based shaping.

    Args:
        grid_size: Side length of the square grid (default 8).
        n_obstacles: Number of randomly placed obstacles (default 10).
        max_steps: Maximum steps before truncation (default 200).
        reward_mode: One of "sparse", "dense", or "shaped".
        render_mode: None or "rgb_array".
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 10}

    def __init__(
        self,
        grid_size: int = 8,
        n_obstacles: int = 10,
        max_steps: int = 200,
        reward_mode: str = "dense",
        render_mode: Optional[str] = None,
    ):
        super().__init__()
        assert reward_mode in ("sparse", "dense", "shaped"), (
            f"reward_mode must be 'sparse', 'dense', or 'shaped', got '{reward_mode}'"
        )
        assert n_obstacles < grid_size * grid_size - 2, (
            "Too many obstacles — need at least 2 free cells for agent and goal."
        )

        self.grid_size = grid_size
        self.n_obstacles = n_obstacles
        self.max_steps = max_steps
        self.reward_mode = reward_mode
        self.render_mode = render_mode

        # Observation: [agent_row/N, agent_col/N, goal_row/N, goal_col/N, flat_obstacle_grid]
        obs_size = 4 + grid_size * grid_size
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(obs_size,), dtype=np.float32
        )

        # Actions: UP=0, RIGHT=1, DOWN=2, LEFT=3
        self.action_space = spaces.Discrete(4)
        self._action_deltas = {
            0: (-1, 0),  # UP
            1: (0, 1),   # RIGHT
            2: (1, 0),   # DOWN
            3: (0, -1),  # LEFT
        }

        # State (set in reset)
        self._obstacle_grid: Optional[np.ndarray] = None
        self._agent_pos: Optional[tuple[int, int]] = None
        self._goal_pos: Optional[tuple[int, int]] = None
        self._step_count: int = 0
        self._trail: list[tuple[int, int]] = []

    def _manhattan_distance(self, pos_a: tuple[int, int], pos_b: tuple[int, int]) -> int:
        return abs(pos_a[0] - pos_b[0]) + abs(pos_a[1] - pos_b[1])

    def _potential(self, pos: tuple[int, int]) -> float:
        """Potential function for shaped rewards: phi(s) = -d(s, goal) / (2*N)."""
        return -self._manhattan_distance(pos, self._goal_pos) / (2 * self.grid_size)

    def _get_obs(self) -> np.ndarray:
        n = self.grid_size
        obs = np.zeros(4 + n * n, dtype=np.float32)
        obs[0] = self._agent_pos[0] / n
        obs[1] = self._agent_pos[1] / n
        obs[2] = self._goal_pos[0] / n
        obs[3] = self._goal_pos[1] / n
        obs[4:] = self._obstacle_grid.flatten().astype(np.float32)
        return obs

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)

        n = self.grid_size

        # Place obstacles
        self._obstacle_grid = np.zeros((n, n), dtype=np.int8)
        all_positions = [(r, c) for r in range(n) for c in range(n)]
        obstacle_indices = self.np_random.choice(
            len(all_positions), size=self.n_obstacles, replace=False
        )
        for idx in obstacle_indices:
            r, c = all_positions[idx]
            self._obstacle_grid[r, c] = 1

        # Place agent and goal on free cells
        free_cells = [
            (r, c)
            for r in range(n)
            for c in range(n)
            if self._obstacle_grid[r, c] == 0
        ]
        chosen = self.np_random.choice(len(free_cells), size=2, replace=False)
        self._agent_pos = free_cells[chosen[0]]
        self._goal_pos = free_cells[chosen[1]]

        self._step_count = 0
        self._trail = [self._agent_pos]

        return self._get_obs(), {"agent_pos": self._agent_pos, "goal_pos": self._goal_pos}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        assert self.action_space.contains(action), f"Invalid action {action}"

        self._step_count += 1
        old_pos = self._agent_pos

        # Compute new position
        dr, dc = self._action_deltas[action]
        new_r = self._agent_pos[0] + dr
        new_c = self._agent_pos[1] + dc

        # Check bounds and obstacles — agent stays in place on collision
        if (
            0 <= new_r < self.grid_size
            and 0 <= new_c < self.grid_size
            and self._obstacle_grid[new_r, new_c] == 0
        ):
            self._agent_pos = (new_r, new_c)

        self._trail.append(self._agent_pos)

        # Check termination
        reached_goal = self._agent_pos == self._goal_pos
        terminated = reached_goal
        truncated = self._step_count >= self.max_steps

        # Compute reward based on mode
        reward = self._compute_reward(old_pos, reached_goal)

        info = {
            "agent_pos": self._agent_pos,
            "goal_pos": self._goal_pos,
            "steps": self._step_count,
            "reached_goal": reached_goal,
        }

        return self._get_obs(), reward, terminated, truncated, info

    def _compute_reward(self, old_pos: tuple[int, int], reached_goal: bool) -> float:
        if self.reward_mode == "sparse":
            return 1.0 if reached_goal else 0.0

        elif self.reward_mode == "dense":
            if reached_goal:
                return 1.0
            return -self._manhattan_distance(self._agent_pos, self._goal_pos) / (
                2 * self.grid_size
            )

        else:  # shaped (potential-based)
            if reached_goal:
                return 1.0
            gamma = 0.99
            return gamma * self._potential(self._agent_pos) - self._potential(old_pos)

    def render(self) -> Optional[np.ndarray]:
        if self.render_mode != "rgb_array":
            return None

        cell_size = 32
        n = self.grid_size
        img = np.full((n * cell_size, n * cell_size, 3), 255, dtype=np.uint8)

        for r in range(n):
            for c in range(n):
                y, x = r * cell_size, c * cell_size

                if self._obstacle_grid[r, c] == 1:
                    # Black obstacle
                    img[y : y + cell_size, x : x + cell_size] = [40, 40, 40]
                elif (r, c) in self._trail[:-1]:
                    # Light blue trail
                    img[y : y + cell_size, x : x + cell_size] = [200, 220, 255]

        # Goal — red
        gy, gx = self._goal_pos[0] * cell_size, self._goal_pos[1] * cell_size
        img[gy : gy + cell_size, gx : gx + cell_size] = [220, 60, 60]

        # Agent — green
        ay, ax = self._agent_pos[0] * cell_size, self._agent_pos[1] * cell_size
        img[ay : ay + cell_size, ax : ax + cell_size] = [60, 180, 75]

        # Grid lines
        for i in range(n + 1):
            img[i * cell_size : i * cell_size + 1, :] = [180, 180, 180]
            img[:, i * cell_size : i * cell_size + 1] = [180, 180, 180]

        return img
