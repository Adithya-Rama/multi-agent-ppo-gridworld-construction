# Cooperative MARL — Emergent Role Specialisation in Block Construction

**Deep Learning Project** | ANU Master of Computing (Advanced)

Two cooperative agents learn to build a target structure on a 2D grid using shared-policy Proximal Policy Optimisation (PPO). We ablate three reward structures and measure emergent role specialisation via cosine distance between agent behaviour vectors.

---

## Project Overview

| Component | Description |
|---|---|
| **Environment** | 2-agent 16×16 grid-world, Minecraft-like block placement |
| **Policy** | Shared CNN actor-critic (both agents, same weights) |
| **Algorithm** | Multi-agent PPO with GAE, entropy bonus, gradient clipping |
| **Reward types** | Shared global · Difference (marginal) · Role-conditioned |
| **Specialisation** | Cosine distance between per-agent behaviour vectors |
| **Ablations** | 3 reward types × 3 seeds × 2 grid sizes = 18 experiments |

### Observation Space

Each agent receives a `(4, H, W)` tensor:

| Channel | Contents |
|---|---|
| 0 | Placed blocks (current grid state) |
| 1 | Target structure mask |
| 2 | Agent 0 position (one-hot) |
| 3 | Agent 1 position (one-hot) |

### Action Space

| Action | Meaning |
|---|---|
| 0 | Move up |
| 1 | Move down |
| 2 | Move left |
| 3 | Move right |
| 4 | Place block at current cell |
| 5 | No-op |

---

## Repository Structure

```
project/
├── env/
│   ├── gridworld.py        # MultiAgentGridWorld environment
│   └── rewards.py          # SharedGlobalReward / DifferenceReward / RoleConditionedReward
│
├── marl/
│   ├── networks.py         # SharedCNNPolicy (Conv → MLP → policy/value heads)
│   ├── buffer.py           # RolloutBuffer with GAE computation
│   └── ppo.py              # PPOTrainer (shared optimizer, rollout, update)
│
├── experiments/
│   ├── train.py            # Main training loop + CLI
│   ├── evaluate.py         # Checkpoint evaluation + plot generation
│   └── ablations.py        # Full ablation sweep runner
│
├── metrics/
│   ├── specialization.py   # SpecializationTracker, cosine distance metric
│   └── evaluation.py       # EvaluationMetrics, evaluate_policy()
│
├── utils/
│   ├── config.py           # YAML config loader, dot-access Config, merge
│   ├── logging.py          # TensorBoard + CSV + JSON logger
│   └── checkpoint.py       # CheckpointManager (local + Google Drive)
│
├── notebooks/
│   └── train_colab.ipynb   # End-to-end Colab training notebook
│
├── configs/
│   ├── shared.yaml
│   ├── difference.yaml
│   └── role.yaml
│
├── results/                # Auto-populated during training
└── checkpoints/            # Auto-populated during training
```

---

## Setup

### Requirements

```
Python >= 3.9
PyTorch >= 2.0
numpy
pyyaml
matplotlib
tensorboard
```

### Install

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/YOUR_REPO.git
cd YOUR_REPO

# Create environment (conda or venv)
conda create -n marl python=3.10 -y
conda activate marl

# Install dependencies
pip install torch torchvision numpy pyyaml matplotlib tensorboard
```

---

## Local Training

### Quick start (default: shared reward, 16×16 grid, seed 42)

```bash
python experiments/train.py --config configs/shared.yaml
```

### Override reward type

```bash
python experiments/train.py --config configs/difference.yaml
python experiments/train.py --config configs/role.yaml
```

### Override any parameter via CLI

```bash
python experiments/train.py \
    --config configs/shared.yaml \
    --reward_type role \
    --grid_size 12 \
    --seed 123 \
    --total_updates 2000
```

### Resume from latest checkpoint

```bash
python experiments/train.py --config configs/shared.yaml --resume
```

---

## Colab Training

1. Open `notebooks/train_colab.ipynb` in Google Colab
2. Set **Runtime → Change runtime type → T4 GPU**
3. Edit `REPO_URL` in Step 2 to point to your GitHub repo
4. Run all cells

The notebook will:
- Mount Google Drive
- Clone the repo
- Install dependencies
- Train with your chosen config
- Save checkpoints to Drive
- Display training plots inline
- Support resuming from Drive checkpoints

---

## Resume Training

### Local resume

```bash
python experiments/train.py --config configs/shared.yaml --resume
```

Checkpoints are loaded from `checkpoints/<exp_name>/latest/`.

### Colab resume from Drive

In the notebook, set `RESUME = True` in Step 4. The checkpoint manager will:
1. Copy the latest checkpoint from Drive to local
2. Restore policy weights, optimizer state, and step counter
3. Continue training from where it stopped

---

## Run Ablations

### Full ablation (3 reward × 3 seeds × 2 grids = 18 runs)

```bash
python experiments/ablations.py
```

### Quick smoke test

```bash
python experiments/ablations.py --total_updates 100 --n_seeds 1
```

### Custom sweep

```bash
python experiments/ablations.py \
    --reward_types shared role \
    --seeds 42 123 \
    --grid_sizes 16 \
    --total_updates 500
```

Results are saved to:

```
results/
├── shared/
│   ├── seed42/grid16/final_results.json
│   └── seed123/grid16/final_results.json
├── difference/...
├── role/...
└── final_results.csv          ← aggregated table
```

---

## Evaluate a Checkpoint

```bash
# Evaluate latest checkpoint with default config
python experiments/evaluate.py \
    --checkpoint checkpoints/shared_seed42_grid16/latest \
    --config configs/shared.yaml \
    --n_episodes 50

# Generate plots from existing log directory
python experiments/evaluate.py \
    --plot_only \
    --log_dir results/shared_seed42_grid16
```

---

## Generate Plots

Plots are generated automatically at the end of training. To regenerate manually:

```bash
python experiments/evaluate.py --plot_only --log_dir results/shared_seed42_grid16
```

Saved plots:

| File | Description |
|---|---|
| `learning_curve.png` | Mean episode reward over updates |
| `completion_rate.png` | Fraction of structure completed per episode |
| `specialization.png` | Cosine distance between agent behaviour vectors |
| `accuracy.png` | Structure placement precision (eval) |
| `entropy.png` | Policy entropy over training |

---

## TensorBoard

```bash
tensorboard --logdir results/
```

Then open `http://localhost:6006` in your browser.

---

## Specialisation Metric

We measure agent specialisation using cosine distance between 4-D behaviour vectors:

```
agent_i behaviour = [move_ratio, place_ratio, left_region_ratio, right_region_ratio]

specialisation_index = 1 - cosine_similarity(agent_0_behaviour, agent_1_behaviour)
```

A value of **0** means the agents behave identically (no specialisation).
A value near **1** means the agents have maximally differentiated roles.

---

## Reward Structures

### 1. Shared Global Reward

```
r_global = +1.0 × (correct blocks placed)
         + -0.5 × (wrong blocks placed)
         + -0.01 (step penalty)
Both agents receive r_global.
```

### 2. Difference Reward

```
r_agent_i = +1.0  if agent i placed a correct block
           + -0.5  if agent i placed a wrong block
           + +0.2  × (completion progress)
           + -0.01 (step penalty)
```

### 3. Role-Conditioned Reward

```
Agent 0 → assigned LEFT half  (columns < grid_size // 2)
Agent 1 → assigned RIGHT half (columns ≥ grid_size // 2)

r_agent_i = +1.0  if placed correct block in own region
           + -0.5  if placed wrong block in own region
           + -0.3  if placed any block in wrong region
           + -0.01 (step penalty)
```

---

## Reproducibility

Seeds are fixed across all RNG sources:

```python
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
```

Environment seed controls:
- Agent initial positions
- (Optional) target pattern randomisation

---

## Model Architecture

```
Input:  (batch, 4, H, W)
          ↓
Conv2d(4→32, 3×3, pad=1) + ReLU
          ↓
Conv2d(32→64, 3×3, pad=1) + ReLU
          ↓
AdaptiveAvgPool2d(4×4)  →  (batch, 1024)
          ↓
Linear(1024→256) + ReLU
          ↙           ↘
Policy head         Value head
Linear(256→6)      Linear(256→1)
Categorical         scalar V(s)
```

**Total parameters:** ~600K (works on CPU)

---

## Citation

If you use this code, please cite:

```bibtex
@misc{marl_construction_2025,
  title  = {Cooperative MARL for Emergent Role Specialisation},
  author = {YOUR NAME},
  year   = {2025},
  note   = {ANU COMP8536 Deep Learning Project}
}
```

---

## License

MIT License. See `LICENSE` for details.
