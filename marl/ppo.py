"""
Multi-Agent PPO Trainer with a shared policy network.

Both agents use the same SharedCNNPolicy weights and the same optimizer.
Per-episode, each agent independently samples actions and collects experience.
At update time, experience from both agents is pooled for a joint gradient step.

Key hyperparameters follow CleanRL / Stable-Baselines3 conventions.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple

from marl.networks import SharedCNNPolicy
from marl.buffer  import RolloutBuffer


class PPOTrainer:
    """
    Proximal Policy Optimization trainer for shared multi-agent policy.

    Parameters
    ----------
    n_channels      : observation channels (default 4)
    grid_size       : grid side length (default 16)
    n_actions       : discrete action space size (default 6)
    hidden_dim      : MLP hidden width (default 256)
    lr              : Adam learning rate (default 3e-4)
    gamma           : discount factor (default 0.99)
    gae_lambda      : GAE λ (default 0.95)
    clip_eps        : PPO clip ε (default 0.2)
    value_coef      : value-loss coefficient (default 0.5)
    entropy_coef    : entropy-bonus coefficient (default 0.01)
    max_grad_norm   : gradient clip norm (default 0.5)
    n_epochs        : PPO update epochs per rollout (default 4)
    batch_size      : mini-batch size (default 64)
    buffer_size     : rollout buffer length in steps (default 2048)
    device          : "cpu" or "cuda"
    """

    def __init__(
        self,
        n_channels:    int   = 4,
        grid_size:     int   = 16,
        n_actions:     int   = 6,
        hidden_dim:    int   = 256,
        lr:            float = 3e-4,
        gamma:         float = 0.99,
        gae_lambda:    float = 0.95,
        clip_eps:      float = 0.2,
        value_coef:    float = 0.5,
        entropy_coef:  float = 0.01,
        max_grad_norm: float = 0.5,
        n_epochs:      int   = 4,
        batch_size:    int   = 64,
        buffer_size:   int   = 2048,
        device:        str   = "cpu",
    ):
        self.gamma         = gamma
        self.gae_lambda    = gae_lambda
        self.clip_eps      = clip_eps
        self.value_coef    = value_coef
        self.entropy_coef  = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.n_epochs      = n_epochs
        self.batch_size    = batch_size
        self.buffer_size   = buffer_size
        self.device        = device

        # ── Shared policy ─────────────────────────────────────────────
        self.policy = SharedCNNPolicy(
            n_channels = n_channels,
            grid_size  = grid_size,
            n_actions  = n_actions,
            hidden_dim = hidden_dim,
        ).to(device)

        # ── Shared optimizer ──────────────────────────────────────────
        self.optimizer = torch.optim.Adam(
            self.policy.parameters(), lr=lr, eps=1e-5
        )

        # ── Rollout buffer ────────────────────────────────────────────
        obs_shape   = (n_channels, grid_size, grid_size)
        self.buffer = RolloutBuffer(
            buffer_size = buffer_size,
            n_agents    = 2,
            obs_shape   = obs_shape,
            gamma       = gamma,
            gae_lambda  = gae_lambda,
            device      = device,
        )

        # ── Global counters (for checkpointing / scheduling) ──────────
        self.n_updates   = 0
        self.total_steps = 0

    # ------------------------------------------------------------------
    # Action sampling (inference)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def get_actions(
        self,
        obs_list: List[np.ndarray],
    ) -> Tuple[List[int], List[float], List[float]]:
        """
        Sample an action for each agent from the shared policy.

        Args:
            obs_list : per-agent observations, each (C, H, W)

        Returns:
            actions   : list of int actions
            log_probs : list of float log-probabilities
            values    : list of float value estimates
        """
        self.policy.eval()
        actions, log_probs, values = [], [], []

        for obs in obs_list:
            t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
            a, lp, _, v = self.policy.get_action_and_value(t)
            actions.append(a.item())
            log_probs.append(lp.item())
            values.append(v.item())

        return actions, log_probs, values

    # ------------------------------------------------------------------
    # Rollout collection
    # ------------------------------------------------------------------

    def collect_rollout(self, env, n_steps: int) -> Dict[str, float]:
        """
        Run environment for n_steps, storing transitions in the buffer.

        Handles automatic episode resets. If a rollout ends mid-episode,
        the value bootstrap is computed from the final (non-terminal) state.

        Args:
            env     : MultiAgentGridWorld instance (reward fn already set)
            n_steps : number of environment steps to collect

        Returns:
            rollout_stats dict:
                mean_episode_reward, mean_episode_length,
                completion_rate, n_episodes
        """
        self.buffer.reset()

        ep_rewards     = []
        ep_lengths     = []
        ep_completions = []
        cur_reward     = [0.0, 0.0]
        cur_length     = 0

        obs  = env.reset()
        done = False

        for _ in range(n_steps):
            actions, log_probs, values = self.get_actions(obs)
            next_obs, rewards, done, info = env.step(actions)

            self.buffer.add(
                obs       = obs,
                actions   = actions,
                rewards   = rewards,
                values    = values,
                log_probs = log_probs,
                done      = done,
            )

            for i in range(env.n_agents):
                cur_reward[i] += rewards[i]
            cur_length     += 1
            self.total_steps += 1

            if done:
                ep_rewards.append(float(np.mean(cur_reward)))
                ep_lengths.append(cur_length)
                ep_completions.append(info["completion_ratio"])
                cur_reward = [0.0, 0.0]
                cur_length = 0
                obs        = env.reset()
            else:
                obs = next_obs

        # ── Bootstrap value for the last state ────────────────────────
        if done:
            last_values = [0.0] * env.n_agents
        else:
            with torch.no_grad():
                last_values = []
                for agent_obs in obs:
                    t  = torch.FloatTensor(agent_obs).unsqueeze(0).to(self.device)
                    lv = self.policy.get_value(t)
                    last_values.append(lv.item())

        self.buffer.compute_gae(last_values)

        return {
            "mean_episode_reward" : float(np.mean(ep_rewards))     if ep_rewards else 0.0,
            "mean_episode_length" : float(np.mean(ep_lengths))     if ep_lengths else n_steps,
            "completion_rate"     : float(np.mean(ep_completions)) if ep_completions else 0.0,
            "n_episodes"          : len(ep_rewards),
        }

    # ------------------------------------------------------------------
    # PPO update
    # ------------------------------------------------------------------

    def update(self) -> Dict[str, float]:
        """
        Perform PPO update over the collected rollout buffer.

        Returns dict of averaged training statistics:
            policy_loss, value_loss, entropy, total_loss,
            approx_kl, clip_fraction
        """
        self.policy.train()

        stats = dict(
            policy_loss=0.0, value_loss=0.0, entropy=0.0,
            total_loss=0.0,  approx_kl=0.0, clip_fraction=0.0,
            n_batches=0,
        )

        for _ in range(self.n_epochs):
            for batch in self.buffer.get_batches(self.batch_size):
                obs_b      = batch["obs"]
                actions_b  = batch["actions"]
                old_lp_b   = batch["log_probs"]
                adv_b      = batch["advantages"]
                returns_b  = batch["returns"]

                # Normalize advantages (per mini-batch)
                adv_b = (adv_b - adv_b.mean()) / (adv_b.std() + 1e-8)

                # ── Forward pass ──────────────────────────────────────
                _, new_lp, entropy, new_val = self.policy.get_action_and_value(
                    obs_b, action=actions_b
                )

                # ── Policy loss (clipped surrogate) ───────────────────
                log_ratio = new_lp - old_lp_b
                ratio     = torch.exp(log_ratio)

                surr1 = ratio * adv_b
                surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * adv_b
                policy_loss = -torch.min(surr1, surr2).mean()

                # ── Value loss ────────────────────────────────────────
                value_loss  = 0.5 * F.mse_loss(new_val, returns_b)

                # ── Entropy bonus (exploration) ───────────────────────
                entropy_loss = -entropy.mean()

                # ── Combined loss ─────────────────────────────────────
                total_loss = (
                    policy_loss
                    + self.value_coef   * value_loss
                    + self.entropy_coef * entropy_loss
                )

                # ── Gradient step ─────────────────────────────────────
                self.optimizer.zero_grad()
                total_loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()

                # ── Stats ─────────────────────────────────────────────
                with torch.no_grad():
                    approx_kl    = ((ratio - 1) - log_ratio).mean().item()
                    clip_frac    = ((ratio - 1).abs() > self.clip_eps).float().mean().item()

                stats["policy_loss"]  += policy_loss.item()
                stats["value_loss"]   += value_loss.item()
                stats["entropy"]      += entropy.mean().item()
                stats["total_loss"]   += total_loss.item()
                stats["approx_kl"]    += approx_kl
                stats["clip_fraction"]+= clip_frac
                stats["n_batches"]    += 1

        # ── Average over batches ──────────────────────────────────────
        nb = max(1, stats.pop("n_batches"))
        for k in stats:
            stats[k] /= nb

        self.n_updates += 1
        self.buffer.reset()
        return stats

    # ------------------------------------------------------------------
    # Checkpoint helpers
    # ------------------------------------------------------------------

    def get_state(self) -> Dict:
        """Return serialisable trainer state for checkpointing."""
        return {
            "policy_state_dict"   : self.policy.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "n_updates"           : self.n_updates,
            "total_steps"         : self.total_steps,
        }

    def load_state(self, state: Dict) -> None:
        """Restore trainer state from a checkpoint dict."""
        self.policy.load_state_dict(state["policy_state_dict"])
        self.optimizer.load_state_dict(state["optimizer_state_dict"])
        self.n_updates   = state.get("n_updates",    0)
        self.total_steps = state.get("total_steps",  0)

    def set_lr(self, new_lr: float) -> None:
        """Update learning rate (for linear decay schedules)."""
        for pg in self.optimizer.param_groups:
            pg["lr"] = new_lr
