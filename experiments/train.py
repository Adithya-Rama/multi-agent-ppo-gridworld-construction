"""
Main training script for cooperative MARL construction task.

Supports:
    - Local and Colab training
    - All three reward structures
    - Configurable grid sizes and seeds
    - Auto-checkpointing and resume
    - TensorBoard + CSV + JSON logging

Usage
-----
    python experiments/train.py --config configs/shared.yaml
    python experiments/train.py --reward_type role --grid_size 12 --seed 1
    python experiments/train.py --config configs/shared.yaml --resume
"""

import argparse
import os
import random
import sys
import time

import numpy as np
import torch

# ── Allow running from repo root ──────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env.gridworld  import MultiAgentGridWorld
from env.rewards    import get_reward_function
from marl.ppo       import PPOTrainer
from metrics.specialization import SpecializationTracker
from metrics.evaluation     import evaluate_policy
from utils.config    import build_config, save_config
from utils.logging   import TrainingLogger
from utils.checkpoint import CheckpointManager


# ──────────────────────────────────────────────────────────────────────
# Seed
# ──────────────────────────────────────────────────────────────────────

def set_seed(seed: int) -> None:
    """Fix all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


# ──────────────────────────────────────────────────────────────────────
# Experiment name builder
# ──────────────────────────────────────────────────────────────────────

def make_experiment_name(cfg) -> str:
    reward  = cfg.experiment.reward_type
    seed    = cfg.experiment.seed
    grid    = cfg.env.grid_size
    return f"{reward}_seed{seed}_grid{grid}"


# ──────────────────────────────────────────────────────────────────────
# Training loop
# ──────────────────────────────────────────────────────────────────────

def train(cfg, resume: bool = False) -> dict:
    """
    Run one full training experiment.

    Args:
        cfg    : Config object (from utils.config.build_config)
        resume : if True, load latest checkpoint before training

    Returns:
        dict of final evaluation results
    """
    # ── Setup ─────────────────────────────────────────────────────────
    set_seed(cfg.experiment.seed)

    exp_name = make_experiment_name(cfg)
    device   = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n{'='*60}")
    print(f"  Experiment : {exp_name}")
    print(f"  Device     : {device}")
    print(f"  Reward     : {cfg.experiment.reward_type}")
    print(f"  Grid       : {cfg.env.grid_size}×{cfg.env.grid_size}")
    print(f"  Seed       : {cfg.experiment.seed}")
    print(f"{'='*60}\n")

    # ── Environment ───────────────────────────────────────────────────
    env = MultiAgentGridWorld(
        grid_size      = cfg.env.grid_size,
        max_steps      = cfg.env.max_steps,
        reward_type    = cfg.experiment.reward_type,
        target_pattern = cfg.env.target_pattern,
        seed           = cfg.experiment.seed,
    )

    reward_kwargs = {
        "step_penalty"    : cfg.reward.step_penalty,
        "completion_bonus": cfg.reward.completion_bonus,
        "correct_reward"  : cfg.reward.correct_reward,
        "wrong_penalty"   : cfg.reward.wrong_penalty,
    }
    if cfg.experiment.reward_type == "difference":
        reward_kwargs["progress_bonus"] = cfg.reward.progress_bonus
    if cfg.experiment.reward_type == "role":
        reward_kwargs["wrong_region_penalty"] = cfg.reward.wrong_region_penalty

    reward_fn = get_reward_function(cfg.experiment.reward_type, **reward_kwargs)
    env.set_reward_function(reward_fn)

    # ── Trainer ───────────────────────────────────────────────────────
    trainer = PPOTrainer(
        n_channels    = env.n_channels,
        grid_size     = env.grid_size,
        n_actions     = env.n_actions,
        hidden_dim    = cfg.policy.hidden_dim,
        lr            = cfg.training.lr,
        gamma         = cfg.training.gamma,
        gae_lambda    = cfg.training.gae_lambda,
        clip_eps      = cfg.training.clip_eps,
        value_coef    = cfg.training.value_coef,
        entropy_coef  = cfg.training.entropy_coef,
        max_grad_norm = cfg.training.max_grad_norm,
        n_epochs      = cfg.training.n_epochs,
        batch_size    = cfg.training.batch_size,
        buffer_size   = cfg.training.buffer_size,
        device        = device,
    )
    print(f"  Policy params: {trainer.policy.count_parameters():,}")

    # ── Logger ────────────────────────────────────────────────────────
    log_dir = os.path.join(cfg.logging.log_dir, exp_name)
    logger  = TrainingLogger(
        log_dir         = cfg.logging.log_dir,
        experiment_name = exp_name,
        use_tensorboard = cfg.logging.use_tensorboard,
    )

    # ── Checkpoint ────────────────────────────────────────────────────
    ckpt_mgr = CheckpointManager(
        checkpoint_dir  = cfg.checkpoint.checkpoint_dir,
        experiment_name = exp_name,
        save_every      = cfg.checkpoint.save_every_updates,
        use_drive       = cfg.checkpoint.use_drive,
        drive_path      = cfg.checkpoint.drive_path,
    )

    # Save config for reproducibility
    save_config(cfg, os.path.join(log_dir, "config.yaml"))

    # ── Resume ────────────────────────────────────────────────────────
    start_update = 0
    if resume and ckpt_mgr.latest_exists():
        meta = ckpt_mgr.load(trainer)
        if meta:
            start_update = meta.get("step", 0)
            print(f"[Resume] Continuing from update {start_update}")

    # ── Specialization tracker ────────────────────────────────────────
    spec_tracker = SpecializationTracker(window=50)

    # ── Main training loop ────────────────────────────────────────────
    total_updates = cfg.experiment.total_updates
    log_interval  = cfg.experiment.log_interval
    eval_interval = cfg.experiment.eval_interval

    t0 = time.time()

    for update in range(start_update, total_updates):
        # Collect rollout
        rollout_stats = trainer.collect_rollout(env, n_steps=cfg.training.buffer_size)

        # PPO update
        ppo_stats = trainer.update()

        # Specialization (from last episode in rollout)
        bvecs     = env.get_behaviour_vectors()
        last_info = env._build_info()
        spec_idx  = spec_tracker.update(bvecs, last_info)

        # ── Logging ───────────────────────────────────────────────────
        if (update + 1) % log_interval == 0:
            elapsed = time.time() - t0
            fps     = trainer.total_steps / max(elapsed, 1)

            logger.log_training_step(
                step          = update + 1,
                rollout_stats = rollout_stats,
                ppo_stats     = ppo_stats,
                spec_index    = spec_tracker.current_specialization(),
            )

            print(
                f"Update {update+1:4d}/{total_updates} | "
                f"Rew={rollout_stats['mean_episode_reward']:+6.2f} | "
                f"CR={rollout_stats['completion_rate']:.2f} | "
                f"Spec={spec_tracker.current_specialization():.3f} | "
                f"PLoss={ppo_stats['policy_loss']:.3f} | "
                f"Ent={ppo_stats['entropy']:.3f} | "
                f"FPS={fps:.0f}"
            )

        # ── Evaluation ────────────────────────────────────────────────
        if (update + 1) % eval_interval == 0:
            eval_env = MultiAgentGridWorld(
                grid_size      = cfg.env.grid_size,
                max_steps      = cfg.env.max_steps,
                reward_type    = cfg.experiment.reward_type,
                target_pattern = cfg.env.target_pattern,
                seed           = cfg.experiment.seed + 1000,  # separate eval seed
            )
            eval_env.set_reward_function(
                get_reward_function(cfg.experiment.reward_type, **reward_kwargs)
            )

            eval_results = evaluate_policy(
                trainer    = trainer,
                env        = eval_env,
                n_episodes = cfg.evaluation.n_eval_episodes,
                deterministic = cfg.evaluation.deterministic,
            )
            logger.log_eval(eval_results, step=update + 1)
            cr   = eval_results.get("completion_rate", 0.0)
            acc  = eval_results.get("structure_accuracy", 0.0)
            spec = eval_results.get("specialization_index_mean", 0.0)
            print(
                f"  [EVAL]  CR={cr:.3f}  Acc={acc:.3f}  Spec={spec:.3f}"
            )

        # ── Checkpoint ────────────────────────────────────────────────
        ckpt_mgr.save(
            trainer = trainer,
            config  = cfg,
            step    = update + 1,
            metrics = {
                "completion_rate": rollout_stats.get("completion_rate", 0.0),
                "specialization" : spec_tracker.current_specialization(),
            },
        )

    # ── Final evaluation ──────────────────────────────────────────────
    print("\n[Final Evaluation]")
    final_env = MultiAgentGridWorld(
        grid_size      = cfg.env.grid_size,
        max_steps      = cfg.env.max_steps,
        reward_type    = cfg.experiment.reward_type,
        target_pattern = cfg.env.target_pattern,
        seed           = cfg.experiment.seed + 9999,
    )
    final_env.set_reward_function(
        get_reward_function(cfg.experiment.reward_type, **reward_kwargs)
    )

    final_results = evaluate_policy(
        trainer    = trainer,
        env        = final_env,
        n_episodes = cfg.evaluation.n_eval_episodes * 2,
        deterministic = True,
    )
    final_results["reward_type"]  = cfg.experiment.reward_type
    final_results["seed"]         = cfg.experiment.seed
    final_results["grid_size"]    = cfg.env.grid_size
    final_results["total_updates"] = total_updates
    final_results["spec_summary"] = spec_tracker.summary()

    logger.log_eval(final_results, step=total_updates)

    # Force-save final checkpoint
    ckpt_mgr.save(trainer, cfg, step=total_updates, metrics=final_results, force=True)

    logger.close()

    # Save plots if configured
    if cfg.logging.save_plots:
        try:
            from experiments.evaluate import generate_plots
            generate_plots(log_dir=log_dir, history=logger.history)
        except Exception as e:
            print(f"[Plot] Could not generate plots: {e}")

    print(f"\n[Done] Experiment '{exp_name}' complete.")
    print(f"       Completion rate : {final_results.get('completion_rate', 0):.3f}")
    print(f"       Structure acc.  : {final_results.get('structure_accuracy', 0):.3f}")
    print(f"       Specialization  : {final_results.get('specialization_index_mean', 0):.3f}")

    return final_results


# ──────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="MARL Construction Task Trainer")
    p.add_argument("--config",       type=str,   default=None,
                   help="Path to YAML config file (e.g. configs/shared.yaml)")
    p.add_argument("--reward_type",  type=str,   default=None,
                   choices=["shared", "difference", "role"],
                   help="Override reward type")
    p.add_argument("--grid_size",    type=int,   default=None,
                   help="Override grid size")
    p.add_argument("--seed",         type=int,   default=None,
                   help="Override random seed")
    p.add_argument("--total_updates",type=int,   default=None,
                   help="Override total training updates")
    p.add_argument("--resume",       action="store_true",
                   help="Resume from latest checkpoint")
    p.add_argument("--use_drive",    action="store_true",
                   help="Enable Google Drive checkpointing (Colab)")
    p.add_argument("--drive_path",   type=str,
                   default="/content/drive/MyDrive/marl_checkpoints",
                   help="Google Drive checkpoint path")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    # Build override dict from CLI args
    overrides = {}
    if args.reward_type:
        overrides.setdefault("experiment", {})["reward_type"] = args.reward_type
    if args.grid_size:
        overrides.setdefault("env", {})["grid_size"] = args.grid_size
    if args.seed is not None:
        overrides.setdefault("experiment", {})["seed"] = args.seed
    if args.total_updates:
        overrides.setdefault("experiment", {})["total_updates"] = args.total_updates
    if args.use_drive:
        overrides.setdefault("checkpoint", {})["use_drive"] = True
        overrides.setdefault("checkpoint", {})["drive_path"] = args.drive_path

    cfg = build_config(yaml_path=args.config, overrides=overrides)
    train(cfg, resume=args.resume)
