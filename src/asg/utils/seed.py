"""Seed and reproducibility utilities for ASG."""

import os
import random

import numpy as np
import torch


def set_seed(seed: int) -> np.random.Generator:
    """Set global random seeds for deterministic execution and return a NumPy Generator.

    Args:
        seed: Integer seed.

    Returns:
        np.random.Generator configured with the specified seed.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    return np.random.default_rng(seed)
