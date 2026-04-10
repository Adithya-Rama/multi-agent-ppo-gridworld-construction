"""
Evaluation metrics and policy evaluation utilities.

Computes standard research-grade metrics:
    completion_rate      — fraction of episodes where structure is fully built
    structure_accuracy   — precision of block placements
    steps_to_completion  — mean steps for successful episodes
    specialization_index — cosine distance between agent behaviour vectors
"""

import numpy as np
import torch
from typing import Dict, List, Optional

from metrics.specialization import SpecializationTracker, compute_specialization_index


class EvaluationMetrics:
    """
    Accumulates episode outcomes and computes aggregate evaluation metrics.

    Usage
    -----
    metrics = EvaluationMetrics()
    for ep in range(n_eval_episodes):
        ...
        metrics.record(info, ep_reward, ep_steps, behaviour_vectors)
    results = metrics.compute()
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self._rewards:        List[float] = []
        self._steps:          List[int]   = []
        self._completed:      List[bool]  = []
        self._accuracies:     List[float] = []
        self._completions:    List[float] = []
        self._spec_indices:   List[float] = []

    def record(
        self,
        info:              Dict,
        episode_reward:    float,
        episode_steps:     int,
        behaviour_vectors: Optional[List[np.ndarray]] = None,
    ) -> None:
        """Record one evaluation episode."""
        self._rewards.append(episode_reward)
        self._steps.append(episode_steps)
        self._completed.append(bool(info.get("is_complete", False)))
        self._accuracies.append(float(info.get("structure_accuracy", 0.0)))
        self._completions.append(float(info.get("completion_ratio", 0.0)))

        if behaviour_vectors is not None:
            self._spec_indices.append(
                compute_specialization_index(behaviour_vectors)
            )

    def compute(self) -> Dict[str, float]:
        """Return aggregated evaluation metrics."""
        n = len(self._rewards)
        if n == 0:
            return {}

        completed       = np.array(self._completed, dtype=float)
        completed_steps = [
            s for s, c in zip(self._steps, self._completed) if c
        ]

        results = {
            "n_episodes"         : n,
            "completion_rate"    : float(completed.mean()),
            "mean_reward"        : float(np.mean(self._rewards)),
            "std_reward"         : float(np.std(self._rewards)),
            "structure_accuracy" : float(np.mean(self._accuracies)),
            "completion_ratio"   : float(np.mean(self._completions)),
        }

        if completed_steps:
            results["steps_to_completion_mean"] = float(np.mean(completed_steps))
            results["steps_to_completion_std"]  = float(np.std(completed_steps))
        else:
            results["steps_to_completion_mean"] = float("nan")
            results["steps_to_completion_std"]  = float("nan")

        if self._spec_indices:
            results["specialization_index_mean"] = float(np.mean(self._spec_indices))
            results["specialization_index_std"]  = float(np.std(self._spec_indices))
        else:
            results["specialization_index_mean"] = 0.0
            results["specialization_index_std"]  = 0.0

        return results


def evaluate_policy(
    trainer,
    env,
    n_episodes:  int  = 20,
    deterministic: bool = False,
    render:      bool = False,
) -> Dict[str, float]:
    """
    Run n_episodes of evaluation with the current policy.

    Args:
        trainer       : PPOTrainer instance (policy used for inference)
        env           : MultiAgentGridWorld instance
        n_episodes    : number of evaluation episodes
        deterministic : if True, use argmax instead of sampling
        render        : if True, print ASCII render each step

    Returns:
        dict of evaluation metrics
    """
    metrics = EvaluationMetrics()
    tracker = SpecializationTracker(window=n_episodes)

    trainer.policy.eval()

    for ep in range(n_episodes):
        obs         = env.reset()
        done        = False
        ep_reward   = 0.0
        ep_steps    = 0
        last_info   = {}

        while not done:
            if deterministic:
                actions = _greedy_actions(trainer, obs)
            else:
                actions, _, _ = trainer.get_actions(obs)

            obs, rewards, done, info = env.step(actions)
            ep_reward += float(np.mean(rewards))
            ep_steps  += 1
            last_info  = info

            if render:
                print(env.render())

        bvecs = env.get_behaviour_vectors()
        spec  = tracker.update(bvecs, last_info)
        metrics.record(last_info, ep_reward, ep_steps, bvecs)

    results = metrics.compute()
    results.update({
        f"spec_{k}": v
        for k, v in tracker.summary().items()
        if k.startswith("spec_")
    })
    return results


def _greedy_actions(trainer, obs_list: List[np.ndarray]) -> List[int]:
    """Select greedy (argmax) actions — no sampling noise."""
    import torch
    trainer.policy.eval()
    actions = []
    with torch.no_grad():
        for obs in obs_list:
            t      = torch.FloatTensor(obs).unsqueeze(0).to(trainer.device)
            logits, _ = trainer.policy(t)
            a      = logits.argmax(dim=-1).item()
            actions.append(a)
    return actions
