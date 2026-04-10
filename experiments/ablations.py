"""
Ablation runner — sweeps reward type × seed × grid size.

Saves per-run results under:
    results/<reward_type>/seed<N>/grid<G>/

Aggregates results into:
    results/final_results.csv

Usage
-----
    # Full ablation (all combinations)
    python experiments/ablations.py

    # Quick smoke-test with fewer updates
    python experiments/ablations.py --total_updates 50 --n_seeds 1

    # Only specific reward types
    python experiments/ablations.py --reward_types shared role
"""

import argparse
import csv
import json
import os
import sys
import time
from itertools import product
from typing import Dict, List

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.config import build_config
from experiments.train import train
from experiments.evaluate import generate_plots


# ──────────────────────────────────────────────────────────────────────
# Default ablation grid
# ──────────────────────────────────────────────────────────────────────

DEFAULT_REWARD_TYPES = ["shared", "difference", "role"]
DEFAULT_SEEDS        = [42, 123, 999]
DEFAULT_GRID_SIZES   = [12, 16]


# ──────────────────────────────────────────────────────────────────────
# Single run wrapper
# ──────────────────────────────────────────────────────────────────────

def run_single(
    reward_type:   str,
    seed:          int,
    grid_size:     int,
    total_updates: int,
    base_results:  str = "results",
) -> Dict:
    """Run one training configuration and return evaluation metrics."""

    overrides = {
        "experiment": {
            "reward_type"  : reward_type,
            "seed"         : seed,
            "total_updates": total_updates,
            "log_interval" : max(1, total_updates // 50),
            "eval_interval": max(1, total_updates // 10),
            "save_interval": max(1, total_updates // 5),
        },
        "env": {
            "grid_size": grid_size,
        },
        "logging": {
            "log_dir"    : os.path.join(base_results, reward_type, f"seed{seed}"),
            "save_plots" : True,
        },
        "checkpoint": {
            "checkpoint_dir"    : os.path.join("checkpoints", reward_type, f"seed{seed}"),
            "save_every_updates": max(1, total_updates // 5),
        },
    }

    cfg = build_config(overrides=overrides)
    print(f"\n{'─'*60}")
    print(f"  ABLATION: reward={reward_type}  seed={seed}  grid={grid_size}")
    print(f"{'─'*60}")

    t0      = time.time()
    results = train(cfg)
    elapsed = time.time() - t0

    results["reward_type"] = reward_type
    results["seed"]        = seed
    results["grid_size"]   = grid_size
    results["elapsed_s"]   = round(elapsed, 1)

    return results


# ──────────────────────────────────────────────────────────────────────
# Aggregation
# ──────────────────────────────────────────────────────────────────────

def aggregate_results(all_results: List[Dict], output_path: str) -> None:
    """Summarise all ablation results and write final_results.csv."""
    if not all_results:
        return

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    # Collect all field names
    fieldnames = list({k for r in all_results for k in r if not isinstance(r[k], dict)})
    fieldnames = sorted(fieldnames)

    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in all_results:
            row = {k: v for k, v in r.items() if not isinstance(v, dict)}
            writer.writerow(row)

    print(f"\n[Ablation] Saved aggregated results → {output_path}")
    _print_summary(all_results)


def _print_summary(all_results: List[Dict]) -> None:
    """Print a concise comparison table."""
    print("\n" + "="*70)
    print(f"{'Reward':<14} {'Grid':<6} {'Seed':<6} {'CR':<8} {'Acc':<8} {'Spec':<8}")
    print("─"*70)

    # Group by (reward_type, grid_size) → list of per-seed metrics
    groups: Dict[tuple, List] = {}
    for r in all_results:
        key = (r.get("reward_type", "?"), r.get("grid_size", "?"))
        groups.setdefault(key, []).append(r)

    for (reward, grid), runs in sorted(groups.items()):
        crs   = [r.get("completion_rate",           0.0) for r in runs]
        accs  = [r.get("structure_accuracy",         0.0) for r in runs]
        specs = [r.get("specialization_index_mean",  0.0) for r in runs]

        for i, run in enumerate(runs):
            seed = run.get("seed", "?")
            cr   = run.get("completion_rate",          0.0)
            acc  = run.get("structure_accuracy",        0.0)
            spec = run.get("specialization_index_mean", 0.0)
            print(f"{str(reward):<14} {str(grid):<6} {str(seed):<6} {cr:<8.3f} {acc:<8.3f} {spec:<8.3f}")

        # Mean row
        print(f"{'  → mean':<14} {str(grid):<6} {'all':<6} "
              f"{np.mean(crs):<8.3f} {np.mean(accs):<8.3f} {np.mean(specs):<8.3f}")
        print()


# ──────────────────────────────────────────────────────────────────────
# Comparison plots
# ──────────────────────────────────────────────────────────────────────

def generate_comparison_plots(all_results: List[Dict], output_dir: str) -> None:
    """Generate bar charts comparing reward types across grid sizes."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[Plot] matplotlib required for comparison plots.")
        return

    os.makedirs(output_dir, exist_ok=True)

    metrics   = ["completion_rate", "structure_accuracy", "specialization_index_mean"]
    ylabels   = ["Completion Rate", "Structure Accuracy", "Specialization Index"]
    filenames = ["compare_completion.png", "compare_accuracy.png", "compare_specialization.png"]

    for metric, ylabel, fname in zip(metrics, ylabels, filenames):
        fig, axes = plt.subplots(1, len(DEFAULT_GRID_SIZES), figsize=(5 * len(DEFAULT_GRID_SIZES), 4),
                                 sharey=True)
        if len(DEFAULT_GRID_SIZES) == 1:
            axes = [axes]

        for ax, grid in zip(axes, DEFAULT_GRID_SIZES):
            runs_for_grid = [r for r in all_results if r.get("grid_size") == grid]
            reward_types  = sorted({r.get("reward_type") for r in runs_for_grid})
            means         = []
            stds          = []

            for rt in reward_types:
                vals = [r.get(metric, 0.0) for r in runs_for_grid if r.get("reward_type") == rt]
                means.append(float(np.mean(vals)) if vals else 0.0)
                stds.append(float(np.std(vals))   if vals else 0.0)

            x      = np.arange(len(reward_types))
            colors = ["#4C72B0", "#DD8452", "#55A868"][:len(reward_types)]
            bars   = ax.bar(x, means, yerr=stds, capsize=5, color=colors, alpha=0.85)
            ax.set_xticks(x)
            ax.set_xticklabels(reward_types, rotation=15)
            ax.set_title(f"Grid {grid}×{grid}")
            ax.set_xlabel("Reward Type")
            ax.set_ylim(0, None)
            ax.grid(axis="y", alpha=0.3)

        axes[0].set_ylabel(ylabel)
        fig.suptitle(ylabel, fontsize=13, fontweight="bold")
        fig.tight_layout()
        path = os.path.join(output_dir, fname)
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"[Plot] Saved → {path}")


# ──────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="MARL Ablation Study Runner")
    p.add_argument("--reward_types",   nargs="+", default=DEFAULT_REWARD_TYPES,
                   help="Reward types to sweep")
    p.add_argument("--seeds",          nargs="+", type=int, default=DEFAULT_SEEDS,
                   help="Random seeds")
    p.add_argument("--grid_sizes",     nargs="+", type=int, default=DEFAULT_GRID_SIZES,
                   help="Grid sizes to sweep")
    p.add_argument("--total_updates",  type=int, default=1000,
                   help="Training updates per run")
    p.add_argument("--results_dir",    type=str, default="results",
                   help="Root results directory")
    p.add_argument("--skip_existing",  action="store_true",
                   help="Skip configurations that already have results")
    return p.parse_args()


def main():
    args = parse_args()

    all_results   = []
    n_total       = len(args.reward_types) * len(args.seeds) * len(args.grid_sizes)
    n_done        = 0
    n_failed      = 0
    global_start  = time.time()

    print(f"\n{'='*60}")
    print(f"  MARL Ablation Study")
    print(f"  Reward types : {args.reward_types}")
    print(f"  Seeds        : {args.seeds}")
    print(f"  Grid sizes   : {args.grid_sizes}")
    print(f"  Updates/run  : {args.total_updates}")
    print(f"  Total runs   : {n_total}")
    print(f"{'='*60}\n")

    for reward_type, seed, grid_size in product(
        args.reward_types, args.seeds, args.grid_sizes
    ):
        n_done += 1
        print(f"\n[{n_done}/{n_total}] {reward_type} | seed={seed} | grid={grid_size}")

        # Skip if requested and results already exist
        if args.skip_existing:
            result_path = os.path.join(
                args.results_dir, reward_type, f"seed{seed}", f"grid{grid_size}",
                "final_results.json"
            )
            if os.path.isfile(result_path):
                print(f"  [SKIP] Results exist: {result_path}")
                with open(result_path) as f:
                    all_results.append(json.load(f))
                continue

        try:
            result = run_single(
                reward_type   = reward_type,
                seed          = seed,
                grid_size     = grid_size,
                total_updates = args.total_updates,
                base_results  = args.results_dir,
            )
            all_results.append(result)

            # Save per-run result
            per_run_dir = os.path.join(
                args.results_dir, reward_type, f"seed{seed}", f"grid{grid_size}"
            )
            os.makedirs(per_run_dir, exist_ok=True)
            per_run_path = os.path.join(per_run_dir, "final_results.json")
            with open(per_run_path, "w") as f:
                json.dump({k: v for k, v in result.items() if not isinstance(v, dict)},
                          f, indent=2, default=str)

        except Exception as e:
            n_failed += 1
            print(f"  [ERROR] Run failed: {e}")
            import traceback
            traceback.print_exc()

    # ── Aggregate ──────────────────────────────────────────────────────
    aggregate_path = os.path.join(args.results_dir, "final_results.csv")
    aggregate_results(all_results, aggregate_path)

    # ── Comparison plots ───────────────────────────────────────────────
    generate_comparison_plots(all_results, output_dir=args.results_dir)

    elapsed = time.time() - global_start
    print(f"\n[Ablation Complete] {n_done - n_failed}/{n_total} runs succeeded in {elapsed/60:.1f} min")
    print(f"[Results] → {args.results_dir}/final_results.csv")


if __name__ == "__main__":
    main()
