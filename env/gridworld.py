"""
Multi-Agent Grid World Environment for Cooperative Block Construction.

Two agents cooperate to build a target structure on a 2D grid.
Agents observe the grid state as a 4-channel image and can move or place blocks.

Observation channels (per agent):
    0: placed blocks      — current grid state (1=block, 0=empty)
    1: target structure   — goal mask (1=needs block, 0=empty)
    2: agent 0 position   — one-hot spatial encoding
    3: agent 1 position   — one-hot spatial encoding

Actions:
    0: move up
    1: move down
    2: move left
    3: move right
    4: place block at current cell
    5: noop
"""

import numpy as np
import copy
from typing import List, Tuple, Dict, Optional


# Action index constants
ACTION_UP    = 0
ACTION_DOWN  = 1
ACTION_LEFT  = 2
ACTION_RIGHT = 3
ACTION_PLACE = 4
ACTION_NOOP  = 5

N_ACTIONS = 6
N_AGENTS  = 2
N_CHANNELS = 4  # placed, target, agent0_pos, agent1_pos


class MultiAgentGridWorld:
    """
    Cooperative multi-agent grid world construction environment.

    Two agents share the same discrete grid and must collaboratively
    fill all cells marked in a fixed target structure mask.
    Episode ends when all target cells are filled OR max_steps reached.
    """

    def __init__(
        self,
        grid_size: int = 16,
        max_steps: int = 500,
        reward_type: str = "shared",
        target_pattern: str = "cross",
        seed: Optional[int] = None,
    ):
        self.grid_size     = grid_size
        self.max_steps     = max_steps
        self.reward_type   = reward_type
        self.target_pattern = target_pattern
        self.n_agents      = N_AGENTS
        self.n_actions     = N_ACTIONS
        self.n_channels    = N_CHANNELS
        self.obs_shape     = (N_CHANNELS, grid_size, grid_size)

        # Reproducible RNG
        self.seed = seed
        self.rng  = np.random.RandomState(seed)

        # Build fixed target structure
        self.target         = self._generate_target(target_pattern)
        self.n_target_cells = int(self.target.sum())
        self.target_cells   = set(map(tuple, np.argwhere(self.target == 1)))

        # Reward function (injected by training code)
        self._reward_fn = None

        # Mutable episode state — populated in reset()
        self.grid                      = None
        self.agent_positions           = None
        self.step_count                = 0
        self.episode_placements        = [0, 0]
        self.episode_correct_placements = [0, 0]
        self.agent_region_counts       = [[0, 0], [0, 0]]   # [agent][left, right]
        self.agent_move_counts         = [0, 0]
        self.agent_place_counts        = [0, 0]

    # ------------------------------------------------------------------
    # Target structure generators
    # ------------------------------------------------------------------

    def _generate_target(self, pattern: str) -> np.ndarray:
        """Return a binary (float32) target mask of shape (grid_size, grid_size)."""
        g      = self.grid_size
        center = g // 2
        target = np.zeros((g, g), dtype=np.float32)

        if pattern == "cross":
            arm = max(2, g // 6)
            target[center - arm : center + arm + 1, center] = 1.0
            target[center, center - arm : center + arm + 1] = 1.0

        elif pattern == "rect":
            m = g // 4
            target[m : g - m, m]         = 1.0
            target[m : g - m, g - m - 1] = 1.0
            target[m, m : g - m]         = 1.0
            target[g - m - 1, m : g - m] = 1.0

        elif pattern == "diagonal":
            n = min(g // 2, 8)
            for i in range(n):
                r1, c1 = center - n // 2 + i, center - n // 2 + i
                r2, c2 = center - n // 2 + i, center + n // 2 - i
                for r, c in [(r1, c1), (r2, c2)]:
                    if 0 <= r < g and 0 <= c < g:
                        target[r, c] = 1.0

        elif pattern == "checkerboard":
            start = center - 2
            for i in range(4):
                for j in range(4):
                    if (i + j) % 2 == 0:
                        r, c = start + i, start + j
                        if 0 <= r < g and 0 <= c < g:
                            target[r, c] = 1.0
        else:
            # fallback: cross
            arm = max(2, g // 6)
            target[center - arm : center + arm + 1, center] = 1.0
            target[center, center - arm : center + arm + 1] = 1.0

        return target

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_reward_function(self, reward_fn) -> None:
        """Inject external reward function (called before training loop)."""
        self._reward_fn = reward_fn

    def reset(self) -> List[np.ndarray]:
        """Reset environment to start of episode. Returns initial observations."""
        self.grid                       = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)
        self.step_count                 = 0
        self.episode_placements         = [0, 0]
        self.episode_correct_placements = [0, 0]
        self.agent_region_counts        = [[0, 0], [0, 0]]
        self.agent_move_counts          = [0, 0]
        self.agent_place_counts         = [0, 0]

        # Place agents at random non-overlapping cells
        occupied = set()
        positions = []
        for _ in range(self.n_agents):
            while True:
                r = self.rng.randint(0, self.grid_size)
                c = self.rng.randint(0, self.grid_size)
                if (r, c) not in occupied:
                    positions.append([r, c])
                    occupied.add((r, c))
                    break
        self.agent_positions = np.array(positions, dtype=np.int32)

        return self._get_observations()

    def step(
        self, actions: List[int]
    ) -> Tuple[List[np.ndarray], List[float], bool, Dict]:
        """
        Advance environment by one timestep.

        Args:
            actions: One action per agent (list of ints)

        Returns:
            observations : list of (n_channels, H, W) arrays
            rewards      : list of floats, one per agent
            done         : bool
            info         : dict with episode statistics
        """
        assert len(actions) == self.n_agents, "Must supply one action per agent."
        self.step_count += 1

        prev_grid    = self.grid.copy()
        placements   = []           # (agent_id, row, col, is_correct)

        # ── 1. Compute desired new positions ──────────────────────────
        desired = self.agent_positions.copy()
        for i, action in enumerate(actions):
            r, c = self.agent_positions[i]
            if action == ACTION_UP:
                desired[i] = [max(0, r - 1), c]
                self.agent_move_counts[i] += 1
            elif action == ACTION_DOWN:
                desired[i] = [min(self.grid_size - 1, r + 1), c]
                self.agent_move_counts[i] += 1
            elif action == ACTION_LEFT:
                desired[i] = [r, max(0, c - 1)]
                self.agent_move_counts[i] += 1
            elif action == ACTION_RIGHT:
                desired[i] = [r, min(self.grid_size - 1, c + 1)]
                self.agent_move_counts[i] += 1
            else:
                desired[i] = [r, c]   # PLACE or NOOP: stay put

        # ── 2. Resolve position conflicts ─────────────────────────────
        # If both agents want the same cell, neither moves
        if np.array_equal(desired[0], desired[1]):
            desired = self.agent_positions.copy()

        self.agent_positions = desired

        # ── 3. Process block placements ───────────────────────────────
        for i, action in enumerate(actions):
            if action == ACTION_PLACE:
                r, c = self.agent_positions[i]
                if self.grid[r, c] == 0:            # cell must be empty
                    self.grid[r, c]  = 1.0
                    is_correct       = self.target[r, c] == 1.0
                    placements.append((i, r, c, is_correct))

                    self.agent_place_counts[i]     += 1
                    self.episode_placements[i]     += 1
                    if is_correct:
                        self.episode_correct_placements[i] += 1

                    # Spatial region tracking (left / right half)
                    mid = self.grid_size // 2
                    region = 0 if c < mid else 1
                    self.agent_region_counts[i][region] += 1

        # ── 4. Compute rewards ────────────────────────────────────────
        if self._reward_fn is not None:
            rewards = self._reward_fn.compute(
                grid            = self.grid,
                prev_grid       = prev_grid,
                target          = self.target,
                agent_positions = self.agent_positions,
                placements      = placements,
                actions         = actions,
                step_count      = self.step_count,
            )
        else:
            rewards = [0.0, 0.0]

        # ── 5. Completion bonus ───────────────────────────────────────
        done = self._check_done()
        if done and self._is_structure_complete():
            cb = getattr(self._reward_fn, "completion_bonus", 10.0)
            rewards = [rewards[i] + cb for i in range(self.n_agents)]

        obs  = self._get_observations()
        info = self._build_info()

        return obs, rewards, done, info

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _get_observations(self) -> List[np.ndarray]:
        """Build 4-channel observation tensors for each agent."""
        ch_agent0 = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)
        ch_agent1 = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)
        ch_agent0[self.agent_positions[0][0], self.agent_positions[0][1]] = 1.0
        ch_agent1[self.agent_positions[1][0], self.agent_positions[1][1]] = 1.0

        obs_list = []
        for _ in range(self.n_agents):
            obs = np.stack(
                [self.grid, self.target, ch_agent0, ch_agent1], axis=0
            )
            obs_list.append(obs)
        return obs_list

    def _check_done(self) -> bool:
        return self.step_count >= self.max_steps or self._is_structure_complete()

    def _is_structure_complete(self) -> bool:
        return bool(np.all(self.grid[self.target == 1] == 1.0))

    def _completion_ratio(self) -> float:
        """Fraction of target cells correctly filled."""
        if self.n_target_cells == 0:
            return 1.0
        return float(np.sum((self.grid == 1) & (self.target == 1))) / self.n_target_cells

    def _structure_accuracy(self) -> float:
        """Precision: fraction of placed blocks that match the target."""
        n_placed = int(self.grid.sum())
        if n_placed == 0:
            return 0.0
        correct = int(np.sum((self.grid == 1) & (self.target == 1)))
        return correct / n_placed

    def _build_info(self) -> Dict:
        return {
            "completion_ratio"           : self._completion_ratio(),
            "structure_accuracy"         : self._structure_accuracy(),
            "step_count"                 : self.step_count,
            "is_complete"                : self._is_structure_complete(),
            "episode_placements"         : self.episode_placements.copy(),
            "episode_correct_placements" : self.episode_correct_placements.copy(),
            "agent_positions"            : self.agent_positions.copy(),
            "agent_region_counts"        : copy.deepcopy(self.agent_region_counts),
            "agent_move_counts"          : self.agent_move_counts.copy(),
            "agent_place_counts"         : self.agent_place_counts.copy(),
        }

    # ------------------------------------------------------------------
    # Specialization support
    # ------------------------------------------------------------------

    def get_behaviour_vectors(self) -> List[np.ndarray]:
        """
        Return a 4-D behaviour feature vector per agent:
            [move_ratio, place_ratio, left_region_ratio, right_region_ratio]

        Used to compute inter-agent specialization (cosine distance).
        """
        vectors = []
        for i in range(self.n_agents):
            total = self.agent_move_counts[i] + self.agent_place_counts[i] + 1e-8
            move_ratio  = self.agent_move_counts[i]  / total
            place_ratio = self.agent_place_counts[i] / total

            total_places = sum(self.agent_region_counts[i]) + 1e-8
            left_ratio   = self.agent_region_counts[i][0] / total_places
            right_ratio  = self.agent_region_counts[i][1] / total_places

            vectors.append(
                np.array([move_ratio, place_ratio, left_ratio, right_ratio], dtype=np.float32)
            )
        return vectors

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def render(self, mode: str = "text") -> Optional[str]:
        """ASCII render of the current grid state."""
        if mode != "text":
            return None
        g = self.grid_size
        display = np.full((g, g), ".", dtype="U1")
        display[self.target == 1] = "T"
        display[(self.grid == 1) & (self.target == 1)] = "#"
        display[(self.grid == 1) & (self.target == 0)] = "X"
        r0, c0 = self.agent_positions[0]
        r1, c1 = self.agent_positions[1]
        display[r0, c0] = "A"
        display[r1, c1] = "B"

        lines = [
            f"Step {self.step_count}/{self.max_steps}  "
            f"Completion: {self._completion_ratio():.1%}  "
            f"Accuracy: {self._structure_accuracy():.1%}"
        ]
        lines += [" ".join(row) for row in display]
        return "\n".join(lines)
