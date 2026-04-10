"""
Shared CNN Actor-Critic Policy for Multi-Agent PPO.

Architecture
────────────
Input  : (batch, n_channels=4, grid_size, grid_size)
Conv1  : Conv2d(4  → 32, kernel=3, pad=1) + ReLU
Conv2  : Conv2d(32 → 64, kernel=3, pad=1) + ReLU
Pool   : AdaptiveAvgPool2d(4×4)           → feature_dim = 64*4*4 = 1024
FC     : Linear(1024 → 256)              + ReLU
Policy : Linear(256  → n_actions)        → Categorical logits
Value  : Linear(256  → 1)               → scalar state value

Both agents share weights. Each agent independently samples its action.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from typing import Optional, Tuple


# ──────────────────────────────────────────────────────────────────────
# Weight initialisation helper
# ──────────────────────────────────────────────────────────────────────

def layer_init(layer: nn.Module, std: float = np.sqrt(2), bias: float = 0.0) -> nn.Module:
    """Orthogonal weight init + constant bias (standard for PPO)."""
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias)
    return layer


# ──────────────────────────────────────────────────────────────────────
# CNN Feature Extractor
# ──────────────────────────────────────────────────────────────────────

class CNNFeatureExtractor(nn.Module):
    """
    Spatial feature extractor for grid-world observations.

    Uses AdaptiveAvgPool so the same architecture works for any grid size.
    """

    def __init__(self, n_channels: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            layer_init(nn.Conv2d(n_channels, 32, kernel_size=3, padding=1)),
            nn.ReLU(),
            layer_init(nn.Conv2d(32, 64, kernel_size=3, padding=1)),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),   # → (batch, 64, 4, 4)
        )
        self.feature_dim = 64 * 4 * 4      # 1024

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, C, H, W) → (batch, 1024)"""
        return self.net(x).flatten(start_dim=1)


# ──────────────────────────────────────────────────────────────────────
# Shared CNN Actor-Critic Policy
# ──────────────────────────────────────────────────────────────────────

class SharedCNNPolicy(nn.Module):
    """
    Shared actor-critic policy for multi-agent PPO.

    A single instance of this network is shared by ALL agents.
    Each agent's observation is passed through the same weights
    to produce independent action distributions and value estimates.

    Parameters
    ----------
    n_channels  : observation channels (default 4)
    grid_size   : grid side length (only informational; pool handles variable size)
    n_actions   : discrete action space size (default 6)
    hidden_dim  : MLP hidden size (default 256)
    """

    def __init__(
        self,
        n_channels:  int = 4,
        grid_size:   int = 16,
        n_actions:   int = 6,
        hidden_dim:  int = 256,
    ):
        super().__init__()
        self.n_actions  = n_actions
        self.hidden_dim = hidden_dim

        # CNN trunk (shared)
        self.cnn = CNNFeatureExtractor(n_channels)

        # MLP trunk (shared)
        self.mlp = nn.Sequential(
            layer_init(nn.Linear(self.cnn.feature_dim, hidden_dim)),
            nn.ReLU(),
        )

        # Policy head — small std → near-uniform initial distribution
        self.policy_head = layer_init(nn.Linear(hidden_dim, n_actions), std=0.01)

        # Value head — std=1 (regression head)
        self.value_head  = layer_init(nn.Linear(hidden_dim, 1), std=1.0)

    # ── Internal helpers ──────────────────────────────────────────────

    def _features(self, obs: torch.Tensor) -> torch.Tensor:
        """obs → shared feature vector."""
        return self.mlp(self.cnn(obs))

    # ── Main forward ──────────────────────────────────────────────────

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns
        -------
        logits : (batch, n_actions)
        values : (batch, 1)
        """
        feat   = self._features(obs)
        logits = self.policy_head(feat)
        values = self.value_head(feat)
        return logits, values

    # ── Combined action + value (used for rollout collection) ─────────

    def get_action_and_value(
        self,
        obs:    torch.Tensor,
        action: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Sample (or evaluate) an action and return associated quantities.

        Args:
            obs    : (batch, C, H, W)
            action : Optional pre-selected action tensor for PPO evaluation.
                     If None, a new action is sampled.

        Returns:
            action   : (batch,) int64
            log_prob : (batch,) log π(a|s)
            entropy  : (batch,) H[π(·|s)]
            value    : (batch,) V(s)
        """
        logits, value = self.forward(obs)
        dist          = Categorical(logits=logits)

        if action is None:
            action = dist.sample()

        log_prob = dist.log_prob(action)
        entropy  = dist.entropy()

        return action, log_prob, entropy, value.squeeze(-1)

    # ── Value-only (used for GAE bootstrap) ───────────────────────────

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        """obs → scalar value estimate (batch,)."""
        return self.value_head(self._features(obs)).squeeze(-1)

    # ── Utility ───────────────────────────────────────────────────────

    def count_parameters(self) -> int:
        """Total trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def __repr__(self) -> str:
        return (
            f"SharedCNNPolicy(n_actions={self.n_actions}, "
            f"hidden_dim={self.hidden_dim}, "
            f"params={self.count_parameters():,})"
        )
