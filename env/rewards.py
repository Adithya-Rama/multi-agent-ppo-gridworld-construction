"""
Reward functions for the multi-agent grid-world construction task.

Three schemes are provided as an ablation study:

1. SharedGlobalReward      — both agents share the same scalar reward
2. DifferenceReward        — marginal contribution approximation per agent
3. RoleConditionedReward   — spatial role assignment (left/right halves)

Usage:
    from env.rewards import get_reward_function
    reward_fn = get_reward_function("shared")
    env.set_reward_function(reward_fn)
"""

import numpy as np
from abc import ABC, abstractmethod
from typing import List, Tuple, Dict


# Type alias for a placement record
Placement = Tuple[int, int, int, bool]   # (agent_id, row, col, is_correct)


class BaseReward(ABC):
    """Abstract base for all reward functions."""

    def __init__(
        self,
        step_penalty: float      = -0.01,
        completion_bonus: float  =  10.0,
        correct_reward: float    =   1.0,
        wrong_penalty: float     =  -0.5,
    ):
        self.step_penalty     = step_penalty
        self.completion_bonus = completion_bonus
        self.correct_reward   = correct_reward
        self.wrong_penalty    = wrong_penalty

    @abstractmethod
    def compute(
        self,
        grid:            np.ndarray,
        prev_grid:       np.ndarray,
        target:          np.ndarray,
        agent_positions: np.ndarray,
        placements:      List[Placement],
        actions:         List[int],
        step_count:      int,
    ) -> List[float]:
        """Return per-agent reward list (length == n_agents)."""


# ──────────────────────────────────────────────────────────────────────
# 1. Shared Global Reward
# ──────────────────────────────────────────────────────────────────────

class SharedGlobalReward(BaseReward):
    """
    All agents share the same global reward signal.

    Reward components (identical for both agents each step):
        +correct_reward  per correct block placed (by any agent)
        +wrong_penalty   per incorrect block placed
        +step_penalty    every timestep
        +completion_bonus  when structure is finished (applied in env)
    """

    def compute(
        self, grid, prev_grid, target, agent_positions,
        placements, actions, step_count
    ) -> List[float]:
        n_correct = sum(1 for _, _, _, ok in placements if ok)
        n_wrong   = sum(1 for _, _, _, ok in placements if not ok)

        global_reward = (
            self.correct_reward * n_correct
            + self.wrong_penalty  * n_wrong
            + self.step_penalty
        )
        return [global_reward, global_reward]


# ──────────────────────────────────────────────────────────────────────
# 2. Difference Reward
# ──────────────────────────────────────────────────────────────────────

class DifferenceReward(BaseReward):
    """
    Individual marginal-contribution approximation.

    Per-agent reward:
        +correct_reward  if THIS agent placed a correct block
        +wrong_penalty   if THIS agent placed a wrong block
        +progress_bonus  proportional to reduction in remaining cells
        +step_penalty    every timestep
    """

    def __init__(self, progress_bonus: float = 0.2, **kwargs):
        super().__init__(**kwargs)
        self.progress_bonus = progress_bonus

    def compute(
        self, grid, prev_grid, target, agent_positions,
        placements, actions, step_count
    ) -> List[float]:
        n_target   = max(1, int(target.sum()))
        prev_done  = int(np.sum((prev_grid == 1) & (target == 1)))
        curr_done  = int(np.sum((grid     == 1) & (target == 1)))
        global_progress = (curr_done - prev_done) / n_target   # ∈ [0, 1]

        rewards = [self.step_penalty, self.step_penalty]

        for agent_id, r, c, is_correct in placements:
            if is_correct:
                rewards[agent_id] += self.correct_reward
                # Progress bonus: this agent contributed to completion
                rewards[agent_id] += self.progress_bonus * global_progress * n_target
            else:
                rewards[agent_id] += self.wrong_penalty

        return rewards


# ──────────────────────────────────────────────────────────────────────
# 3. Role-Conditioned Reward
# ──────────────────────────────────────────────────────────────────────

class RoleConditionedReward(BaseReward):
    """
    Encourages emergent spatial role specialization.

    Agent 0  → assigned to the LEFT  half  (columns  < grid_size // 2)
    Agent 1  → assigned to the RIGHT half  (columns >= grid_size // 2)

    Building in the correct region rewards; wrong region penalizes.
    """

    def __init__(self, wrong_region_penalty: float = -0.3, **kwargs):
        super().__init__(**kwargs)
        self.wrong_region_penalty = wrong_region_penalty
        self._grid_size: int = 0   # inferred on first compute()

    def compute(
        self, grid, prev_grid, target, agent_positions,
        placements, actions, step_count
    ) -> List[float]:
        if self._grid_size == 0:
            self._grid_size = grid.shape[0]

        mid = self._grid_size // 2
        rewards = [self.step_penalty, self.step_penalty]

        for agent_id, r, c, is_correct in placements:
            in_own_region = (agent_id == 0 and c < mid) or (agent_id == 1 and c >= mid)

            if in_own_region:
                rewards[agent_id] += self.correct_reward if is_correct else self.wrong_penalty
            else:
                # Wrong region: apply spatial role penalty regardless of correctness
                rewards[agent_id] += self.wrong_region_penalty

        return rewards


# ──────────────────────────────────────────────────────────────────────
# Factory
# ──────────────────────────────────────────────────────────────────────

_REGISTRY: Dict[str, type] = {
    "shared"     : SharedGlobalReward,
    "difference" : DifferenceReward,
    "role"       : RoleConditionedReward,
}


def get_reward_function(reward_type: str, **kwargs) -> BaseReward:
    """
    Instantiate a reward function by name.

    Args:
        reward_type: one of {"shared", "difference", "role"}
        **kwargs:    passed directly to the reward class constructor

    Returns:
        BaseReward instance
    """
    if reward_type not in _REGISTRY:
        raise ValueError(
            f"Unknown reward_type '{reward_type}'. "
            f"Choose from: {sorted(_REGISTRY.keys())}"
        )
    return _REGISTRY[reward_type](**kwargs)
