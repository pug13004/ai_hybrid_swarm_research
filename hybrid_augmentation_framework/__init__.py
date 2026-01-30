"""
Hybrid Augmentation Framework
============================

A comprehensive, cost-free research framework for investigating advanced
deep learning techniques including:

- EfficientNet-V2 backbones with mixed precision
- Sharpness-Aware Minimization (SAM)
- AdaBelief + Lookahead optimizers
- BOHB hyperparameter optimization
- Self-supervised learning (Barlow Twins)
- Model compression (pruning + quantization)
- Advanced ensemble methods (SWA, Snapshot)
- Automated feature engineering

Architecture:
------------

core/
├── models/          # Model architectures and backbones
├── optimizers/      # Custom optimizers (SAM, AdaBelief, etc.)
├── losses/          # Advanced loss functions (Focal, Label Smoothing)
├── training/        # Training loops, utilities, engines
└── utils/           # Common utilities, data processing

plugins/
├── compression/     # Pruning, quantization engines
├── ensembling/      # SWA, Snapshot ensembling
├── self_supervised/ # Barlow Twins implementation
└── feature_engineering/ # Automated feature generation

experiments/
├── configs/         # Experiment configurations
├── scripts/         # Training and evaluation scripts
└── notebooks/       # Research notebooks and demos

All components are designed to work within 8GB VRAM constraints
and utilize free-tier GPU resources.
"""

__version__ = "1.0.0"
__author__ = "ChampionAgent Research Team"

from .core import *
from .plugins import *

__all__ = [
    "models",
    "optimizers", 
    "losses",
    "training",
    "utils",
    "compression",
    "ensembling",
    "self_supervised",
    "feature_engineering"
]