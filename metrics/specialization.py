"""
Specialization Metric for Multi-Agent Systems.

Measures how differently the two agents behave over an episode or training run.
A high specialization index indicates the agents have developed complementary roles.

Method
------
For each agent, track a 4-D behaviour vector:
    [move_ratio, place_ratio, left_region_ratio, right_region_ratio]

Specialization index = cosine distance between agent behaviour vectors
    spec_index = 1 - cos_similarity(v0, v1)   ∈ [0, 1]

A value near 0 → agents behave identically (no specialization).
A value near 1 → agents are maximally differentiated.
"""

import numpy as np
from collections import deque
from typing import Dict, List, Optional, Tuple


def cosine_distance(u: np.ndarray, v: np.ndarray) -> float:
    """
    Cosine distance = 1 − cosine_similarity.

    Returns a value in [0, 1] where 0 = identical direction, 1 = orthogonal.
    """
    norm_u = np.linalg.norm(u)
    norm_v = np.linalg.norm(v)
    if norm_u < 1e-8 or norm_v < 1e-8:
        return 0.0
    cos_sim = np.dot(u, v) / (norm_u * norm_v)
    return float(1.0 - np.clip(cos_sim, -1.0, 1.0))


def compute_specialization_index(
    behaviour_vectors: List[np.ndarray],
) -> float:
    """
    Compute the specialization index from per-agent behaviour vectors.

    Args:
        behaviour_vectors : list of length n_agents, each a 1D float32 array

    Returns:
        specialization_index ∈ [0, 1]
    """
    assert len(behaviour_vectors) == 2, "Exactly 2 agents expected."
    return cosine_distance(behaviour_vectors[0], behaviour_vectors[1])


class SpecializationTracker:
    """
    Tracks agent behaviour statistics across episodes and computes
    running specialization index.

    Usage
    -----
    tracker = SpecializationTracker(window=100)

    # After each episode:
    tracker.update(env.get_behaviour_vectors(), info)

    # At any point:
    spec_index = tracker.current_specialization()
    summary    = tracker.summary()
    """

    def __init__(self, window: int = 100):
        self.window = window

        # Rolling history of specialization scores
        self._spec_history: deque = deque(maxlen=window)

        # Cumulative behaviour statistics (reset each training run)
        self._cum_move_counts:   List[int]   = [0, 0]
        self._cum_place_counts:  List[int]   = [0, 0]
        self._cum_region_counts: List[List[int]] = [[0, 0], [0, 0]]
        self._cum_episodes:      int         = 0

        # Per-episode history for detailed analysis
        self._episode_specs: List[float] = []

    def update(
        self,
        behaviour_vectors: List[np.ndarray],
        info: Optional[Dict] = None,
    ) -> float:
        """
        Record one episode's behaviour and return the specialization index.

        Args:
            behaviour_vectors : from env.get_behaviour_vectors()
            info              : optional env info dict for extra tracking

        Returns:
            spec_index for this episode
        """
        spec = compute_specialization_index(behaviour_vectors)
        self._spec_history.append(spec)
        self._episode_specs.append(spec)
        self._cum_episodes += 1

        if info is not None:
            for i in range(2):
                self._cum_move_counts[i]  += info.get("agent_move_counts",  [0, 0])[i]
                self._cum_place_counts[i] += info.get("agent_place_counts", [0, 0])[i]
                rc = info.get("agent_region_counts", [[0, 0], [0, 0]])
                self._cum_region_counts[i][0] += rc[i][0]
                self._cum_region_counts[i][1] += rc[i][1]

        return spec

    def current_specialization(self) -> float:
        """Windowed average specialization index (most recent `window` episodes)."""
        if not self._spec_history:
            return 0.0
        return float(np.mean(self._spec_history))

    def cumulative_behaviour_vectors(self) -> List[np.ndarray]:
        """
        Compute behaviour vectors using cumulative (all-episode) statistics.
        Useful for final evaluation.
        """
        vectors = []
        for i in range(2):
            total = (
                self._cum_move_counts[i]
                + self._cum_place_counts[i]
                + 1e-8
            )
            move_ratio  = self._cum_move_counts[i]  / total
            place_ratio = self._cum_place_counts[i] / total

            total_places = sum(self._cum_region_counts[i]) + 1e-8
            left_ratio   = self._cum_region_counts[i][0] / total_places
            right_ratio  = self._cum_region_counts[i][1] / total_places

            vectors.append(
                np.array([move_ratio, place_ratio, left_ratio, right_ratio], dtype=np.float32)
            )
        return vectors

    def cumulative_specialization(self) -> float:
        """Specialization index computed on cumulative behaviour vectors."""
        if self._cum_episodes == 0:
            return 0.0
        return compute_specialization_index(self.cumulative_behaviour_vectors())

    def summary(self) -> Dict:
        """Return a dictionary of all tracked specialization metrics."""
        if not self._episode_specs:
            return {}

        specs     = np.array(self._episode_specs)
        cum_vecs  = self.cumulative_behaviour_vectors()

        return {
            "spec_mean"      : float(specs.mean()),
            "spec_std"       : float(specs.std()),
            "spec_min"       : float(specs.min()),
            "spec_max"       : float(specs.max()),
            "spec_windowed"  : self.current_specialization(),
            "spec_cumulative": self.cumulative_specialization(),
            "n_episodes"     : self._cum_episodes,
            "agent0_behaviour": {
                "move_ratio" : float(cum_vecs[0][0]),
                "place_ratio": float(cum_vecs[0][1]),
                "left_ratio" : float(cum_vecs[0][2]),
                "right_ratio": float(cum_vecs[0][3]),
            },
            "agent1_behaviour": {
                "move_ratio" : float(cum_vecs[1][0]),
                "place_ratio": float(cum_vecs[1][1]),
                "left_ratio" : float(cum_vecs[1][2]),
                "right_ratio": float(cum_vecs[1][3]),
            },
        }

    def history(self) -> List[float]:
        """Full per-episode specialization history."""
        return list(self._episode_specs)

    def reset(self) -> None:
        """Reset all accumulators (useful between ablation runs)."""
        self._spec_history.clear()
        self._cum_move_counts   = [0, 0]
        self._cum_place_counts  = [0, 0]
        self._cum_region_counts = [[0, 0], [0, 0]]
        self._cum_episodes      = 0
        self._episode_specs     = []
