"""
Rollout Buffer with Generalised Advantage Estimation (GAE).

Stores multi-step experience for ALL agents and computes per-agent advantages.
For the shared-policy update, data from both agents is concatenated so the
policy gradient is computed over 2 × buffer_size samples per update.

Reference: Schulman et al. (2017), "Proximal Policy Optimization Algorithms"
           https://arxiv.org/abs/1707.06347
"""

import numpy as np
import torch
from typing import Dict, Generator, List, Tuple


class RolloutBuffer:
    """
    Fixed-size circular rollout buffer for multi-agent PPO.

    Storage is pre-allocated to avoid repeated heap allocation.

    Args:
        buffer_size : number of timesteps per rollout (e.g. 2048)
        n_agents    : number of agents (2)
        obs_shape   : per-agent observation shape, e.g. (4, 16, 16)
        gamma       : discount factor
        gae_lambda  : GAE λ
        device      : torch device for returned tensors
    """

    def __init__(
        self,
        buffer_size: int,
        n_agents:    int,
        obs_shape:   Tuple,
        gamma:       float = 0.99,
        gae_lambda:  float = 0.95,
        device:      str   = "cpu",
    ):
        self.buffer_size = buffer_size
        self.n_agents    = n_agents
        self.obs_shape   = obs_shape
        self.gamma       = gamma
        self.gae_lambda  = gae_lambda
        self.device      = device

        self.reset()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Zero all storage arrays and reset the write pointer."""
        B, A = self.buffer_size, self.n_agents

        # Per-agent arrays
        self.obs       = [np.zeros((B, *self.obs_shape), dtype=np.float32) for _ in range(A)]
        self.actions   = [np.zeros(B, dtype=np.int64)   for _ in range(A)]
        self.rewards   = [np.zeros(B, dtype=np.float32) for _ in range(A)]
        self.values    = [np.zeros(B, dtype=np.float32) for _ in range(A)]
        self.log_probs = [np.zeros(B, dtype=np.float32) for _ in range(A)]
        self.advantages= [np.zeros(B, dtype=np.float32) for _ in range(A)]
        self.returns   = [np.zeros(B, dtype=np.float32) for _ in range(A)]

        # Shared done flag (episode boundary)
        self.dones = np.zeros(B, dtype=np.float32)

        self.ptr  = 0        # write pointer
        self.size = 0        # valid entries

    # ------------------------------------------------------------------
    # Writing
    # ------------------------------------------------------------------

    def add(
        self,
        obs:       List[np.ndarray],
        actions:   List[int],
        rewards:   List[float],
        values:    List[float],
        log_probs: List[float],
        done:      bool,
    ) -> None:
        """
        Store a single transition for all agents.

        Should be called at every environment step during rollout collection.
        """
        idx = self.ptr

        for i in range(self.n_agents):
            self.obs[i][idx]       = obs[i]
            self.actions[i][idx]   = actions[i]
            self.rewards[i][idx]   = rewards[i]
            self.values[i][idx]    = values[i]
            self.log_probs[i][idx] = log_probs[i]

        self.dones[idx] = float(done)

        self.ptr  = (self.ptr + 1) % self.buffer_size
        self.size = min(self.size + 1, self.buffer_size)

    # ------------------------------------------------------------------
    # GAE computation
    # ------------------------------------------------------------------

    def compute_gae(self, last_values: List[float]) -> None:
        """
        Compute GAE advantages and λ-returns for each agent in-place.

        Args:
            last_values : bootstrap V(s_T) for each agent.
                          Pass [0, 0] if the last step was terminal.
        """
        n = self.size

        for i in range(self.n_agents):
            last_adv  = 0.0
            last_val  = last_values[i]

            for t in reversed(range(n)):
                # Episode boundary check
                if t == n - 1:
                    non_terminal = 1.0 - self.dones[t]
                    next_val     = last_val
                else:
                    non_terminal = 1.0 - self.dones[t]
                    next_val     = self.values[i][t + 1]

                # TD residual δ
                delta    = self.rewards[i][t] + self.gamma * next_val * non_terminal - self.values[i][t]
                last_adv = delta + self.gamma * self.gae_lambda * non_terminal * last_adv

                self.advantages[i][t] = last_adv

            # λ-return = advantage + baseline value
            self.returns[i][:n] = self.advantages[i][:n] + self.values[i][:n]

    # ------------------------------------------------------------------
    # Mini-batch generation
    # ------------------------------------------------------------------

    def get_batches(
        self,
        batch_size: int,
    ) -> Generator[Dict[str, torch.Tensor], None, None]:
        """
        Yield shuffled mini-batches for PPO update.

        Data from all agents is concatenated along the batch dimension so
        the shared policy gradient averages over both agents simultaneously.

        Yields dicts with keys:
            obs         : (batch*n_agents, C, H, W)
            actions     : (batch*n_agents,)
            log_probs   : (batch*n_agents,)   — OLD log probs
            advantages  : (batch*n_agents,)
            returns     : (batch*n_agents,)
        """
        n       = self.size
        indices = np.random.permutation(n)

        for start in range(0, n, batch_size):
            idx = indices[start : start + batch_size]

            yield {
                "obs": torch.FloatTensor(
                    np.concatenate([self.obs[i][idx] for i in range(self.n_agents)], axis=0)
                ).to(self.device),

                "actions": torch.LongTensor(
                    np.concatenate([self.actions[i][idx] for i in range(self.n_agents)])
                ).to(self.device),

                "log_probs": torch.FloatTensor(
                    np.concatenate([self.log_probs[i][idx] for i in range(self.n_agents)])
                ).to(self.device),

                "advantages": torch.FloatTensor(
                    np.concatenate([self.advantages[i][idx] for i in range(self.n_agents)])
                ).to(self.device),

                "returns": torch.FloatTensor(
                    np.concatenate([self.returns[i][idx] for i in range(self.n_agents)])
                ).to(self.device),
            }

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def is_full(self) -> bool:
        return self.size >= self.buffer_size

    def __len__(self) -> int:
        return self.size
