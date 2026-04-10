"""
Configuration management for MARL experiments.

Supports YAML loading, dot-access, CLI overrides, and deep merging.

Usage
-----
    cfg = load_config("configs/shared.yaml")
    print(cfg.training.lr)          # dot access
    cfg.training.lr = 1e-4          # mutation
    merged = merge_configs(base, override)
"""

import os
import yaml
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, Optional


# ──────────────────────────────────────────────────────────────────────
# Dot-access config wrapper
# ──────────────────────────────────────────────────────────────────────

class Config:
    """
    Recursive dot-access configuration object built from a dict.

    Nested dicts become nested Config objects, so you can write:
        cfg.env.grid_size  instead of  cfg["env"]["grid_size"]
    """

    def __init__(self, d: Dict[str, Any]):
        for k, v in d.items():
            if isinstance(v, dict):
                setattr(self, k, Config(v))
            else:
                setattr(self, k, v)

    def to_dict(self) -> Dict[str, Any]:
        """Recursively convert back to a plain dict."""
        out = {}
        for k, v in self.__dict__.items():
            if isinstance(v, Config):
                out[k] = v.to_dict()
            else:
                out[k] = v
        return out

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def __repr__(self) -> str:
        return f"Config({self.__dict__})"


# ──────────────────────────────────────────────────────────────────────
# Loaders
# ──────────────────────────────────────────────────────────────────────

def load_config(path: str) -> Config:
    """Load a YAML file and return a Config object."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        d = yaml.safe_load(f)
    return Config(d or {})


def save_config(cfg: Config, path: str) -> None:
    """Serialise a Config object back to YAML."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.dump(cfg.to_dict(), f, default_flow_style=False, sort_keys=False)


def merge_configs(base: Config, override: Config) -> Config:
    """
    Deep-merge two Config objects.
    Values in `override` take precedence over `base`.
    """
    base_d     = base.to_dict()
    override_d = override.to_dict()
    merged     = _deep_merge(base_d, override_d)
    return Config(merged)


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge two dicts; override wins on conflict."""
    result = dict(base)
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result


# ──────────────────────────────────────────────────────────────────────
# Default config (fallback if no YAML supplied)
# ──────────────────────────────────────────────────────────────────────

DEFAULT_CONFIG: Dict[str, Any] = {
    "experiment": {
        "name"        : "marl_construction",
        "reward_type" : "shared",           # shared | difference | role
        "seed"        : 42,
        "log_interval": 10,
        "eval_interval": 50,
        "save_interval": 100,
        "total_updates": 1000,
    },
    "env": {
        "grid_size"     : 16,
        "max_steps"     : 500,
        "target_pattern": "cross",          # cross | rect | diagonal | checkerboard
    },
    "reward": {
        "step_penalty"      : -0.01,
        "completion_bonus"  :  10.0,
        "correct_reward"    :   1.0,
        "wrong_penalty"     :  -0.5,
        "progress_bonus"    :   0.2,        # difference reward only
        "wrong_region_penalty": -0.3,       # role reward only
    },
    "policy": {
        "hidden_dim": 256,
    },
    "training": {
        "lr"           : 3e-4,
        "gamma"        : 0.99,
        "gae_lambda"   : 0.95,
        "clip_eps"     : 0.2,
        "value_coef"   : 0.5,
        "entropy_coef" : 0.01,
        "max_grad_norm": 0.5,
        "n_epochs"     : 4,
        "batch_size"   : 64,
        "buffer_size"  : 2048,
    },
    "logging": {
        "use_tensorboard": True,
        "log_dir"        : "results",
        "save_plots"     : True,
    },
    "checkpoint": {
        "checkpoint_dir"    : "checkpoints",
        "save_every_updates": 100,
        "use_drive"         : False,
        "drive_path"        : "/content/drive/MyDrive/marl_checkpoints",
    },
    "evaluation": {
        "n_eval_episodes": 20,
        "deterministic"  : False,
    },
}


def default_config() -> Config:
    """Return the default configuration as a Config object."""
    return Config(DEFAULT_CONFIG)


def build_config(yaml_path: Optional[str] = None, overrides: Optional[Dict] = None) -> Config:
    """
    Build final config: start from defaults, overlay YAML, then overlay dict overrides.

    Args:
        yaml_path  : optional path to a YAML config file
        overrides  : optional dict of override values (e.g. from argparse)

    Returns:
        Config object
    """
    cfg = default_config()

    if yaml_path is not None:
        yaml_cfg = load_config(yaml_path)
        cfg      = merge_configs(cfg, yaml_cfg)

    if overrides:
        cfg = merge_configs(cfg, Config(overrides))

    return cfg
