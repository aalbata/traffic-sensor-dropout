"""Training curricula: the progressive curriculum and the variants used in ablations and held-out tests."""
from __future__ import annotations

import numpy as np

from . import config

VARIANTS = ("progressive", "clean-only", "uniform-mixed", "fixed-middle", "exclude-tt", "exclude-gc", "lowest-only")

# Condition positions in config.conditions(): 0 clean, 1-3 IID-10/30/50,
# 4-6 TT-25/3, TT-50/6, TT-75/12, 7-9 GC small, medium, large.
_EXCLUDED = {
    "exclude-tt": (4, 5, 6),
    "exclude-gc": (7, 8, 9),
    "lowest-only": (2, 3, 5, 6, 8, 9),
}


def average_frequencies(total_epochs: int = config.EPOCHS) -> np.ndarray:
    """Share of minibatches each condition receives over the progressive curriculum."""
    rows = np.array([config.curriculum_probabilities(e, total_epochs) for e in range(1, total_epochs + 1)])
    return rows.mean(axis=0)


def probabilities(variant: str, epoch: int, total_epochs: int = config.EPOCHS) -> np.ndarray:
    """Per-minibatch condition probabilities for a curriculum variant at a 1-based epoch.

    progressive    the staged curriculum of config.CURRICULUM_STAGES
    clean-only     clean history throughout
    uniform-mixed  the progressive curriculum's average condition frequencies from epoch 1
    fixed-middle   the same family shares, all given to the middle severity of each family
    exclude-tt, exclude-gc, lowest-only
                   the progressive curriculum with the named conditions removed and the
                   remaining probabilities of each stage renormalized
    """
    if variant == "progressive":
        return np.asarray(config.curriculum_probabilities(epoch, total_epochs), dtype=np.float64)
    if variant == "clean-only":
        p = np.zeros(10)
        p[0] = 1.0
        return p
    average = average_frequencies(total_epochs)
    if variant == "uniform-mixed":
        return average
    if variant == "fixed-middle":
        p = np.zeros(10)
        p[0] = average[0]
        p[2] = average[1:4].sum()
        p[5] = average[4:7].sum()
        p[8] = average[7:10].sum()
        return p
    if variant in _EXCLUDED:
        p = np.asarray(config.curriculum_probabilities(epoch, total_epochs), dtype=np.float64).copy()
        p[list(_EXCLUDED[variant])] = 0.0
        if p.sum() == 0:
            p[0] = 1.0
        return p / p.sum()
    raise ValueError(f"unknown curriculum variant {variant}; choose from {VARIANTS}")
