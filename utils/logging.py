"""
Unified logging utility for MARL training.

Writes to three backends simultaneously:
    1. TensorBoard  — scalar time-series for TB viewer
    2. CSV          — flat table for pandas / spreadsheet analysis
    3. JSON         — structured episode records for programmatic access

Usage
-----
    logger = TrainingLogger(log_dir="results/shared/seed0")
    logger.log_scalar("reward/mean", 5.2, step=100)
    logger.log_episode(ep_info_dict, step=100)
    logger.close()
"""

import csv
import json
import os
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional

import numpy as np


# ──────────────────────────────────────────────────────────────────────
# Optional TensorBoard — degrade gracefully if not installed
# ──────────────────────────────────────────────────────────────────────

try:
    from torch.utils.tensorboard import SummaryWriter
    _TB_AVAILABLE = True
except ImportError:
    _TB_AVAILABLE = False


class TrainingLogger:
    """
    Multi-backend training logger.

    All writes are also buffered in-memory under `self.history` for
    easy access from plotting code.

    Args:
        log_dir         : directory for all log files
        experiment_name : used as subdirectory and TB run name
        use_tensorboard : whether to write TensorBoard events
    """

    def __init__(
        self,
        log_dir:          str  = "results",
        experiment_name:  str  = "run",
        use_tensorboard:  bool = True,
    ):
        self.log_dir   = os.path.join(log_dir, experiment_name)
        self.exp_name  = experiment_name
        os.makedirs(self.log_dir, exist_ok=True)

        # ── TensorBoard ──────────────────────────────────────────────
        self.tb_writer = None
        if use_tensorboard and _TB_AVAILABLE:
            self.tb_writer = SummaryWriter(log_dir=self.log_dir)
        elif use_tensorboard and not _TB_AVAILABLE:
            print("[Logger] TensorBoard not found. Install with: pip install tensorboard")

        # ── CSV ───────────────────────────────────────────────────────
        self._csv_path   = os.path.join(self.log_dir, "training_log.csv")
        self._csv_file   = open(self._csv_path, "w", newline="")
        self._csv_writer = None   # initialised on first row (to know columns)
        self._csv_headers_written = False

        # ── JSON ──────────────────────────────────────────────────────
        self._json_path    = os.path.join(self.log_dir, "episodes.jsonl")
        self._json_file    = open(self._json_path, "w")

        # ── In-memory history (for plotting) ─────────────────────────
        self.history: Dict[str, List] = defaultdict(list)
        self._start_time = time.time()

    # ------------------------------------------------------------------
    # Scalar logging
    # ------------------------------------------------------------------

    def log_scalar(self, tag: str, value: float, step: int) -> None:
        """Log a single scalar value."""
        if self.tb_writer is not None:
            self.tb_writer.add_scalar(tag, value, global_step=step)
        self.history[tag].append((step, value))

    def log_scalars(self, scalars: Dict[str, float], step: int) -> None:
        """Log multiple scalars at once."""
        for tag, val in scalars.items():
            self.log_scalar(tag, val, step)

    # ------------------------------------------------------------------
    # Structured episode / update logging
    # ------------------------------------------------------------------

    def log_training_step(
        self,
        step:          int,
        rollout_stats: Dict[str, float],
        ppo_stats:     Dict[str, float],
        spec_index:    float,
    ) -> None:
        """
        Log one PPO update step combining rollout + PPO stats.
        Writes to TensorBoard, CSV, and in-memory history.
        """
        elapsed = time.time() - self._start_time

        row = {
            "step"               : step,
            "elapsed_s"          : round(elapsed, 1),
            "mean_reward"        : rollout_stats.get("mean_episode_reward", 0.0),
            "completion_rate"    : rollout_stats.get("completion_rate", 0.0),
            "n_episodes"         : rollout_stats.get("n_episodes", 0),
            "policy_loss"        : ppo_stats.get("policy_loss", 0.0),
            "value_loss"         : ppo_stats.get("value_loss", 0.0),
            "entropy"            : ppo_stats.get("entropy", 0.0),
            "total_loss"         : ppo_stats.get("total_loss", 0.0),
            "approx_kl"          : ppo_stats.get("approx_kl", 0.0),
            "clip_fraction"      : ppo_stats.get("clip_fraction", 0.0),
            "specialization"     : spec_index,
        }

        # TensorBoard
        if self.tb_writer is not None:
            for tag, val in row.items():
                if tag not in ("step", "elapsed_s"):
                    self.tb_writer.add_scalar(f"train/{tag}", val, global_step=step)

        # CSV
        self._write_csv_row(row)

        # In-memory
        for k, v in row.items():
            self.history[k].append(v)

    def log_episode(self, info: Dict[str, Any], step: int) -> None:
        """Write a JSON record for one episode (appended to .jsonl)."""
        record = {"step": step, **{k: _jsonify(v) for k, v in info.items()}}
        self._json_file.write(json.dumps(record) + "\n")
        self._json_file.flush()

    def log_eval(self, eval_results: Dict[str, float], step: int) -> None:
        """Log evaluation results."""
        if self.tb_writer is not None:
            for k, v in eval_results.items():
                if isinstance(v, (int, float)) and not np.isnan(v):
                    self.tb_writer.add_scalar(f"eval/{k}", v, global_step=step)
        for k, v in eval_results.items():
            self.history[f"eval_{k}"].append(v)

    # ------------------------------------------------------------------
    # CSV helpers
    # ------------------------------------------------------------------

    def _write_csv_row(self, row: Dict[str, Any]) -> None:
        if not self._csv_headers_written:
            self._csv_writer = csv.DictWriter(
                self._csv_file, fieldnames=list(row.keys())
            )
            self._csv_writer.writeheader()
            self._csv_headers_written = True
        self._csv_writer.writerow({k: round(v, 6) if isinstance(v, float) else v
                                   for k, v in row.items()})
        self._csv_file.flush()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Flush and close all backends."""
        if self.tb_writer is not None:
            self.tb_writer.flush()
            self.tb_writer.close()
        self._csv_file.close()
        self._json_file.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


# ──────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────

def _jsonify(v: Any) -> Any:
    """Convert numpy scalars / arrays to JSON-serialisable types."""
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v
