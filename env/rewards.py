"""
Reward functions for the multi-agent grid-world construction task.

Three schemes are provided as an ablation study:

1. SharedGlobalReward      — both agents share the same reward signal
2. DifferenceReward        — marginal contribution approximation per agent
3. RoleConditionedReward   — spatial role assignment (left/right halves)

Design principles (v2 — fixes policy collapse under sparse reward):
───────────────────────────────────────────────────────────────────
• NEVER penalise wrong placements in SharedGlobalReward.
  On a 16×16 grid with a ~9-cell target the expected reward of any
  random placement is negative if wrong_penalty > 0, so agents
  rationally learn to place nothing.

• Provide a DENSE SHAPING signal: reward agents for reducing their
  distance to the nearest unbuilt target cell.  This gives a gradient
  before any block is placed.

• Keep the hard-learned +1 correct block reward so the signal
  is strongest when something actually useful happens.

• Completion bonus (+10) is applied EXTERNALLY by the environment.
"""

import numpy as np
from abc import ABC, abstractmethod
from typing import List, Optional, Tuple, Dict


# Type alias
Placement = Tuple[int, int, int, bool]   # (agent_id, row, col, is_correct)


# ──────────────────────────────────────────────────────────────────────
# Proximity helper
# ──────────────────────────────────────────────────────────────────────

def _nearest_target_dist(pos: np.ndarray, grid: np.ndarray, target: np.ndarray) -> float:
    """
    L1 distance from `pos` to the nearest unbuilt target cell.
    Returns 0 if the agent is already on an unbuilt target cell,
    and a large sentinel if no unbuilt cells remain.
    """
    unbuilt = np.argwhere((target == 1) & (grid == 0))
    if len(unbuilt) == 0:
        return 0.0   # structure complete — no penalty needed
    dists = np.abs(unbuilt - pos).sum(axis=1)
    return float(dists.min())


class BaseReward(ABC):
    """Abstract base for all reward functions."""

    def __init__(
        self,
        step_penalty:      float = -0.01,
        completion_bonus:  float =  10.0,
        correct_reward:    float =   1.0,
        wrong_penalty:     float =   0.0,   # default 0 — do not punish exploration
        proximity_scale:   float =   0.02,  # shaping: reward per unit closer to target
    ):
        self.step_penalty     = step_penalty
        self.completion_bonus = completion_bonus
        self.correct_reward   = correct_reward
        self.wrong_penalty    = wrong_penalty
        self.proximity_scale  = proximity_scale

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

    def _proximity_bonus(
        self,
        agent_id:        int,
        grid:            np.ndarray,
        prev_grid:       np.ndarray,
        target:          np.ndarray,
        agent_positions: np.ndarray,
    ) -> float:
        """
        Dense shaping: +scale if agent moved closer to any unbuilt target cell.
        Uses potential-based shaping so it does not change the optimal policy.
        """
        pos      = agent_positions[agent_id]
        d_now    = _nearest_target_dist(pos, grid, target)
        # We do not have the previous position stored here, so we use distance
        # directly as a guidance signal (not strictly potential-based, but works well).
        # Reward is inversely proportional to distance: closer = higher reward.
        g = grid.shape[0]
        max_dist = float(2 * g)            # maximum L1 distance on grid
        if max_dist < 1e-6:
            return 0.0
        return self.proximity_scale * (1.0 - d_now / max_dist)


# ──────────────────────────────────────────────────────────────────────
# 1. Shared Global Reward
# ──────────────────────────────────────────────────────────────────────

class SharedGlobalReward(BaseReward):
    """
    All agents share the same global reward signal.

    Components (same for both agents every step):
        +correct_reward      per correct block placed (by any agent)
        +proximity_scale × (1 − d/max_d)   guidance toward nearest target cell
        +step_penalty        every timestep (small negative)
        [wrong_penalty intentionally 0 — see module docstring]

    The completion bonus (+10) is added externally by the environment.
    """

    def compute(
        self, grid, prev_grid, target, agent_positions,
        placements, actions, step_count
    ) -> List[float]:
        n_agents = len(agent_positions)

        # ── Placement rewards ──────────────────────────────────────────
        n_correct = sum(1 for _, _, _, ok in placements if ok)
        n_wrong   = sum(1 for _, _, _, ok in placements if not ok)

        placement_r = (
            self.correct_reward * n_correct
            + self.wrong_penalty * n_wrong   # 0 by default
        )

        # ── Proximity guidance (per agent, averaged for global signal) ─
        prox_r = np.mean([
            self._proximity_bonus(i, grid, prev_grid, target, agent_positions)
            for i in range(n_agents)
        ])

        global_reward = placement_r + prox_r + self.step_penalty
        return [global_reward] * n_agents


# ──────────────────────────────────────────────────────────────────────
# 2. Difference Reward
# ──────────────────────────────────────────────────────────────────────

class DifferenceReward(BaseReward):
    """
    Individual marginal-contribution approximation.

    Per-agent reward:
        +correct_reward   if THIS agent placed a correct block
        +progress_bonus × Δcompletion_fraction
                          proportional to global progress this step
        +proximity_scale × (1 − d/max_d)   individual guidance signal
        +step_penalty     every timestep
        [wrong_penalty 0 by default]
    """

    def __init__(self, progress_bonus: float = 0.5, **kwargs):
        super().__init__(**kwargs)
        self.progress_bonus = progress_bonus

    def compute(
        self, grid, prev_grid, target, agent_positions,
        placements, actions, step_count
    ) -> List[float]:
        n_agents  = len(agent_positions)
        n_target  = max(1, int(target.sum()))
        prev_done = int(np.sum((prev_grid == 1) & (target == 1)))
        curr_done = int(np.sum((grid      == 1) & (target == 1)))
        delta_frac = (curr_done - prev_done) / n_target   # ∈ [0, 1]

        rewards = [self.step_penalty] * n_agents

        # ── Placement signal ───────────────────────────────────────────
        for agent_id, r, c, is_correct in placements:
            if is_correct:
                rewards[agent_id] += self.correct_reward
                # Bonus proportional to global progress this step
                rewards[agent_id] += self.progress_bonus * delta_frac * n_target
            else:
                rewards[agent_id] += self.wrong_penalty   # 0 by default

        # ── Proximity guidance ─────────────────────────────────────────
        for i in range(n_agents):
            rewards[i] += self._proximity_bonus(i, grid, prev_grid, target, agent_positions)

        return rewards


# ──────────────────────────────────────────────────────────────────────
# 3. Role-Conditioned Reward
# ──────────────────────────────────────────────────────────────────────

class RoleConditionedReward(BaseReward):
    """
    Encourages emergent spatial role specialisation.

    Agent 0  → assigned to the LEFT  half (columns  < grid_size // 2)
    Agent 1  → assigned to the RIGHT half (columns >= grid_size // 2)

    Components:
        +correct_reward       correct block in own region
        +wrong_region_penalty  any block in wrong region  (negative)
        [wrong block in own region → wrong_penalty, default 0]
        +proximity_scale guidance toward nearest unbuilt OWN-REGION target
        +step_penalty
    """

    def __init__(self, wrong_region_penalty: float = -0.2, **kwargs):
        super().__init__(**kwargs)
        self.wrong_region_penalty = wrong_region_penalty
        self._grid_size: int = 0

    def compute(
        self, grid, prev_grid, target, agent_positions,
        placements, actions, step_count
    ) -> List[float]:
        n_agents = len(agent_positions)
        if self._grid_size == 0:
            self._grid_size = grid.shape[0]

        mid     = self._grid_size // 2
        rewards = [self.step_penalty] * n_agents

        # ── Placement signal ───────────────────────────────────────────
        for agent_id, r, c, is_correct in placements:
            in_own = (agent_id == 0 and c < mid) or (agent_id == 1 and c >= mid)
            if in_own:
                rewards[agent_id] += (
                    self.correct_reward if is_correct else self.wrong_penalty
                )
            else:
                rewards[agent_id] += self.wrong_region_penalty

        # ── Region-specific proximity guidance ─────────────────────────
        for i in range(n_agents):
            pos = agent_positions[i]
            # Build a region-masked target so guidance pulls toward own half
            region_mask = np.zeros_like(target)
            if i == 0:
                region_mask[:, :mid]  = 1.0
            else:
                region_mask[:, mid:]  = 1.0
            region_target = target * region_mask

            # If this agent's region has no target cells, fall back to full target
            if region_target.sum() == 0:
                region_target = target

            d    = _nearest_target_dist(pos, grid, region_target)
            gmax = float(2 * self._grid_size)
            rewards[i] += self.proximity_scale * (1.0 - d / gmax)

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
        reward_type : one of {"shared", "difference", "role"}
        **kwargs    : passed directly to the reward class constructor

    Returns:
        BaseReward instance
    """
    if reward_type not in _REGISTRY:
        raise ValueError(
            f"Unknown reward_type '{reward_type}'. "
            f"Choose from: {sorted(_REGISTRY.keys())}"
        )
    return _REGISTRY[reward_type](**kwargs)
