"""
Checkpoint manager for saving and resuming training.

Supports:
    - Local filesystem checkpointing
    - Google Drive checkpointing (Colab)
    - Automatic periodic saving
    - Safe resume with config validation

Checkpoint structure (one directory per save):
    checkpoints/
        <experiment_name>/
            latest/
                model.pt
                optimizer.pt
                config.yaml
                meta.json
            step_<N>/
                ...
"""

import json
import os
import shutil
import time
from typing import Any, Dict, Optional

import torch
import yaml


class CheckpointManager:
    """
    Manages model checkpoints locally and optionally on Google Drive.

    Args:
        checkpoint_dir  : local root directory for checkpoints
        experiment_name : subdirectory name (e.g. "shared_seed42_grid16")
        save_every      : save a versioned snapshot every N updates
        use_drive       : if True, also copy to `drive_path`
        drive_path      : Google Drive path (Colab only)
    """

    def __init__(
        self,
        checkpoint_dir:  str  = "checkpoints",
        experiment_name: str  = "default",
        save_every:      int  = 100,
        use_drive:       bool = False,
        drive_path:      str  = "/content/drive/MyDrive/marl_checkpoints",
    ):
        self.experiment_name = experiment_name
        self.save_every      = save_every
        self.use_drive       = use_drive
        self.drive_path      = drive_path

        # Local paths
        self.base_dir   = os.path.join(checkpoint_dir, experiment_name)
        self.latest_dir = os.path.join(self.base_dir, "latest")
        os.makedirs(self.latest_dir, exist_ok=True)

        # Drive paths (created on demand)
        self.drive_exp_dir = None
        if use_drive:
            self.drive_exp_dir = os.path.join(drive_path, experiment_name)

    # ------------------------------------------------------------------
    # Saving
    # ------------------------------------------------------------------

    def save(
        self,
        trainer,
        config,
        step:    int,
        metrics: Optional[Dict] = None,
        force:   bool           = False,
    ) -> Optional[str]:
        """
        Save checkpoint if `step` is a multiple of `save_every` (or forced).

        Args:
            trainer : PPOTrainer instance
            config  : Config object
            step    : current update count
            metrics : optional dict of current metrics to embed in meta.json
            force   : save regardless of step interval

        Returns:
            path to the saved checkpoint directory, or None if skipped
        """
        if not force and step % self.save_every != 0:
            return None

        save_dir = self._versioned_dir(step)
        os.makedirs(save_dir, exist_ok=True)

        state = trainer.get_state()

        # Model weights
        torch.save(state["policy_state_dict"],    os.path.join(save_dir, "model.pt"))
        # Optimizer state
        torch.save(state["optimizer_state_dict"], os.path.join(save_dir, "optimizer.pt"))

        # Config snapshot
        cfg_dict = config.to_dict() if hasattr(config, "to_dict") else {}
        with open(os.path.join(save_dir, "config.yaml"), "w") as f:
            yaml.dump(cfg_dict, f, default_flow_style=False)

        # Metadata
        meta = {
            "step"         : step,
            "total_steps"  : state.get("total_steps", 0),
            "n_updates"    : state.get("n_updates", 0),
            "saved_at"     : time.strftime("%Y-%m-%dT%H:%M:%S"),
            "experiment"   : self.experiment_name,
            "metrics"      : metrics or {},
        }
        with open(os.path.join(save_dir, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)

        # Overwrite "latest" symlink / copy
        self._update_latest(save_dir)

        # Mirror to Drive
        if self.use_drive:
            self._sync_to_drive(save_dir, step)

        print(f"[Checkpoint] Saved → {save_dir}")
        return save_dir

    # ------------------------------------------------------------------
    # Loading / Resuming
    # ------------------------------------------------------------------

    def load(
        self,
        trainer,
        step:       Optional[int] = None,
        from_drive: bool          = False,
    ) -> Optional[Dict]:
        """
        Load a checkpoint into trainer.

        Args:
            trainer    : PPOTrainer instance to load into
            step       : load specific versioned step; None → load latest
            from_drive : if True, copy from Drive first

        Returns:
            meta dict from checkpoint, or None if no checkpoint found
        """
        if from_drive and self.use_drive:
            self._sync_from_drive(step)

        load_dir = self._versioned_dir(step) if step is not None else self.latest_dir

        if not os.path.isdir(load_dir):
            print(f"[Checkpoint] No checkpoint found at: {load_dir}")
            return None

        meta_path = os.path.join(load_dir, "meta.json")
        if not os.path.isfile(meta_path):
            print(f"[Checkpoint] meta.json missing in: {load_dir}")
            return None

        with open(meta_path) as f:
            meta = json.load(f)

        device = trainer.device

        # Restore policy weights
        model_path = os.path.join(load_dir, "model.pt")
        if os.path.isfile(model_path):
            state_dict = torch.load(model_path, map_location=device)
            trainer.policy.load_state_dict(state_dict)

        # Restore optimizer state
        opt_path = os.path.join(load_dir, "optimizer.pt")
        if os.path.isfile(opt_path):
            opt_state = torch.load(opt_path, map_location=device)
            trainer.optimizer.load_state_dict(opt_state)

        # Restore counters
        trainer.n_updates   = meta.get("n_updates",   0)
        trainer.total_steps = meta.get("total_steps", 0)

        print(f"[Checkpoint] Loaded ← {load_dir}  (step={meta.get('step')})")
        return meta

    def latest_exists(self) -> bool:
        """Return True if a 'latest' checkpoint exists."""
        return os.path.isfile(os.path.join(self.latest_dir, "meta.json"))

    def get_latest_meta(self) -> Optional[Dict]:
        """Return meta.json of the latest checkpoint without loading weights."""
        meta_path = os.path.join(self.latest_dir, "meta.json")
        if not os.path.isfile(meta_path):
            return None
        with open(meta_path) as f:
            return json.load(f)

    # ------------------------------------------------------------------
    # Google Drive sync
    # ------------------------------------------------------------------

    def _sync_to_drive(self, local_dir: str, step: int) -> None:
        """Copy checkpoint directory to Google Drive."""
        if self.drive_exp_dir is None:
            return
        try:
            os.makedirs(self.drive_exp_dir, exist_ok=True)
            dest = os.path.join(self.drive_exp_dir, f"step_{step:06d}")
            if os.path.isdir(dest):
                shutil.rmtree(dest)
            shutil.copytree(local_dir, dest)
            # Also update Drive latest
            drive_latest = os.path.join(self.drive_exp_dir, "latest")
            if os.path.isdir(drive_latest):
                shutil.rmtree(drive_latest)
            shutil.copytree(local_dir, drive_latest)
            print(f"[Checkpoint] Synced to Drive → {dest}")
        except Exception as e:
            print(f"[Checkpoint] Drive sync failed: {e}")

    def _sync_from_drive(self, step: Optional[int] = None) -> None:
        """Copy checkpoint from Google Drive to local."""
        if self.drive_exp_dir is None:
            return
        try:
            src = (
                os.path.join(self.drive_exp_dir, f"step_{step:06d}")
                if step is not None
                else os.path.join(self.drive_exp_dir, "latest")
            )
            if not os.path.isdir(src):
                print(f"[Checkpoint] Drive path not found: {src}")
                return
            dest = self._versioned_dir(step) if step is not None else self.latest_dir
            if os.path.isdir(dest):
                shutil.rmtree(dest)
            shutil.copytree(src, dest)
            print(f"[Checkpoint] Fetched from Drive ← {src}")
        except Exception as e:
            print(f"[Checkpoint] Drive fetch failed: {e}")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _versioned_dir(self, step: Optional[int]) -> str:
        if step is None:
            return self.latest_dir
        return os.path.join(self.base_dir, f"step_{step:06d}")

    def _update_latest(self, source_dir: str) -> None:
        """Copy `source_dir` → `latest/` (overwrite)."""
        if os.path.isdir(self.latest_dir):
            shutil.rmtree(self.latest_dir)
        shutil.copytree(source_dir, self.latest_dir)

    def list_checkpoints(self):
        """List all available checkpoint step directories."""
        if not os.path.isdir(self.base_dir):
            return []
        return sorted([
            d for d in os.listdir(self.base_dir)
            if d.startswith("step_") and os.path.isdir(os.path.join(self.base_dir, d))
        ])
