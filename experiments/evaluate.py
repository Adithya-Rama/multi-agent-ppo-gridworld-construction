"""
Evaluation and plotting script.

Usage
-----
    # Evaluate a saved checkpoint and generate plots
    python experiments/evaluate.py \
        --checkpoint checkpoints/shared_seed42_grid16/latest \
        --config     configs/shared.yaml

    # Generate plots from an existing training log directory
    python experiments/evaluate.py --plot_only --log_dir results/shared_seed42_grid16
"""

import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env.gridworld  import MultiAgentGridWorld
from env.rewards    import get_reward_function
from marl.ppo       import PPOTrainer
from metrics.evaluation import evaluate_policy
from utils.config    import build_config, load_config


# ──────────────────────────────────────────────────────────────────────
# Plotting
# ──────────────────────────────────────────────────────────────────────

def generate_plots(log_dir: str, history: dict = None) -> None:
    """
    Generate and save training plots from logged history.

    Saves:
        learning_curve.png   — episode reward over updates
        completion_rate.png  — completion rate over updates
        specialization.png   — specialization index over updates
        accuracy.png         — structure accuracy over updates (eval)
    """
    try:
        import matplotlib
        matplotlib.use("Agg")   # Non-interactive backend (works in Colab / headless)
        import matplotlib.pyplot as plt
    except ImportError:
        print("[Plot] matplotlib not found. Install with: pip install matplotlib")
        return

    os.makedirs(log_dir, exist_ok=True)

    # ── Load from CSV if history dict not supplied ─────────────────────
    if history is None:
        history = _load_csv_history(os.path.join(log_dir, "training_log.csv"))

    if not history:
        print("[Plot] No data to plot.")
        return

    steps = history.get("step", list(range(len(next(iter(history.values()))))))

    def _plot(key: str, ylabel: str, title: str, filename: str, smoothing: int = 5) -> None:
        if key not in history:
            return
        vals = np.array(history[key], dtype=float)
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(steps[:len(vals)], vals, alpha=0.35, color="steelblue", linewidth=1, label="Raw")
        if len(vals) >= smoothing:
            kernel = np.ones(smoothing) / smoothing
            smooth = np.convolve(vals, kernel, mode="valid")
            s_steps = steps[smoothing - 1 : len(smooth) + smoothing - 1]
            ax.plot(s_steps[:len(smooth)], smooth, color="steelblue", linewidth=2, label=f"Smooth ({smoothing})")
        ax.set_xlabel("Update step")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        path = os.path.join(log_dir, filename)
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"[Plot] Saved → {path}")

    _plot("mean_reward",     "Mean Episode Reward", "Learning Curve",         "learning_curve.png")
    _plot("completion_rate", "Completion Rate",     "Completion Rate",        "completion_rate.png")
    _plot("specialization",  "Specialization Index","Specialization Index",   "specialization.png")
    _plot("entropy",         "Policy Entropy",      "Entropy over Training",  "entropy.png")
    _plot("policy_loss",     "Policy Loss",         "Policy Loss",            "policy_loss.png")

    # Accuracy from eval columns
    if "eval_structure_accuracy" in history:
        _plot("eval_structure_accuracy", "Structure Accuracy", "Structure Accuracy (Eval)", "accuracy.png", smoothing=3)


def _load_csv_history(csv_path: str) -> dict:
    """Load a training_log.csv into a dict of lists."""
    if not os.path.isfile(csv_path):
        return {}
    history = {}
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            for k, v in row.items():
                try:
                    history.setdefault(k, []).append(float(v))
                except (ValueError, TypeError):
                    history.setdefault(k, []).append(v)
    return history


# ──────────────────────────────────────────────────────────────────────
# CSV summary
# ──────────────────────────────────────────────────────────────────────

def save_final_results(results: dict, output_path: str) -> None:
    """Save evaluation results dict as JSON."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"[Results] Saved → {output_path}")


# ──────────────────────────────────────────────────────────────────────
# Main evaluation routine
# ──────────────────────────────────────────────────────────────────────

def evaluate_checkpoint(
    checkpoint_dir: str,
    config_path:    str = None,
    n_episodes:     int = 50,
    render:         bool = False,
) -> dict:
    """
    Load a checkpoint and run a full evaluation.

    Args:
        checkpoint_dir : path to checkpoint directory containing model.pt
        config_path    : YAML config (if None, looks for config.yaml in ckpt dir)
        n_episodes     : number of eval episodes
        render         : print ASCII frames

    Returns:
        evaluation results dict
    """
    import torch

    # ── Config ────────────────────────────────────────────────────────
    if config_path is None:
        config_path = os.path.join(checkpoint_dir, "config.yaml")

    if os.path.isfile(config_path):
        cfg = build_config(yaml_path=config_path)
    else:
        print("[Eval] No config found. Using defaults.")
        cfg = build_config()

    # ── Meta ──────────────────────────────────────────────────────────
    meta_path = os.path.join(checkpoint_dir, "meta.json")
    meta = {}
    if os.path.isfile(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        print(f"[Eval] Checkpoint step={meta.get('step')}  exp={meta.get('experiment')}")

    # ── Environment ───────────────────────────────────────────────────
    device = "cuda" if torch.cuda.is_available() else "cpu"

    env = MultiAgentGridWorld(
        grid_size      = cfg.env.grid_size,
        max_steps      = cfg.env.max_steps,
        reward_type    = cfg.experiment.reward_type,
        target_pattern = cfg.env.target_pattern,
        seed           = cfg.experiment.seed + 5000,
    )
    reward_fn = get_reward_function(cfg.experiment.reward_type)
    env.set_reward_function(reward_fn)

    # ── Trainer ───────────────────────────────────────────────────────
    trainer = PPOTrainer(
        n_channels = env.n_channels,
        grid_size  = env.grid_size,
        n_actions  = env.n_actions,
        device     = device,
    )

    model_path = os.path.join(checkpoint_dir, "model.pt")
    if os.path.isfile(model_path):
        state_dict = torch.load(model_path, map_location=device)
        trainer.policy.load_state_dict(state_dict)
        print(f"[Eval] Loaded model from {model_path}")
    else:
        print(f"[Eval] WARNING: No model.pt found. Evaluating random policy.")

    # ── Evaluate ──────────────────────────────────────────────────────
    results = evaluate_policy(
        trainer       = trainer,
        env           = env,
        n_episodes    = n_episodes,
        deterministic = True,
        render        = render,
    )
    results.update(meta)

    print("\n[Eval Results]")
    for k, v in results.items():
        if isinstance(v, float):
            print(f"  {k:40s}: {v:.4f}")
        elif isinstance(v, (int, str)):
            print(f"  {k:40s}: {v}")

    return results


# ──────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Evaluate MARL checkpoint and generate plots")
    p.add_argument("--checkpoint",   type=str, default=None,
                   help="Path to checkpoint directory")
    p.add_argument("--config",       type=str, default=None,
                   help="YAML config path (optional)")
    p.add_argument("--log_dir",      type=str, default=None,
                   help="Results directory (for --plot_only)")
    p.add_argument("--n_episodes",   type=int, default=50)
    p.add_argument("--render",       action="store_true")
    p.add_argument("--plot_only",    action="store_true",
                   help="Only generate plots from an existing log dir")
    p.add_argument("--output",       type=str, default=None,
                   help="Path to save evaluation results JSON")
    args = p.parse_args()

    if args.plot_only:
        if args.log_dir is None:
            print("ERROR: --log_dir required with --plot_only")
            sys.exit(1)
        generate_plots(log_dir=args.log_dir)
    elif args.checkpoint:
        results = evaluate_checkpoint(
            checkpoint_dir = args.checkpoint,
            config_path    = args.config,
            n_episodes     = args.n_episodes,
            render         = args.render,
        )
        if args.output:
            save_final_results(results, args.output)
        elif args.log_dir:
            generate_plots(log_dir=args.log_dir)
    else:
        p.print_help()
