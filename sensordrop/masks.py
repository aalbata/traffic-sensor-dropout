"""Deterministic history-removal masks, selection composite and curriculum sampling.

Every random draw comes from a counter-based key, so a mask depends only on the
key and never on the order in which windows or models are processed. Raw 64-bit
outputs of PCG64 seeded through SeedSequence are converted to uniforms here,
which keeps the streams stable across NumPy versions.
"""
from __future__ import annotations

import numpy as np

from . import config
from .config import Condition

DOMAIN_TEST = 1
DOMAIN_SELECTION = 2
DOMAIN_TRAIN = 3
DOMAIN_SCENARIO = 4
DOMAIN_ORDER = 5
DOMAIN_TEACHER = 6
# 7 is the persistent-outage domain (outages.DOMAIN_PERSISTENT).
DOMAIN_CHECK = 8

_TWO_TO_53 = 9007199254740992.0


def uniforms(key: tuple[int, ...], count: int) -> np.ndarray:
    """count uniforms in [0, 1) determined by the integer key."""
    bits = np.random.PCG64(np.random.SeedSequence([int(k) for k in key])).random_raw(count)
    return (np.asarray(bits, dtype=np.uint64) >> np.uint64(11)).astype(np.float64) / _TWO_TO_53


def window_key(domain: int, seed: int, condition: Condition, origin: int, epoch: int = 0) -> tuple[int, ...]:
    """Key of one window's mask; epoch is used only for training corruptions."""
    if domain == DOMAIN_TRAIN:
        return (domain, seed, epoch, condition.code, origin)
    return (domain, seed, condition.code, origin)


class RemovalGenerator:
    """Draws history-removal masks of shape (history, sensors) for one network."""

    def __init__(self, num_nodes: int, order: np.ndarray, history: int = config.HISTORY_STEPS):
        self.num_nodes = num_nodes
        self.order = order
        self.history = history

    def window(self, condition: Condition, key: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
        """Removal mask before intersection with native availability, and the affected sensors.

        The affected-sensor vector marks the temporal-tail subset or the
        geographic cluster; it is all False for clean and independent dropout.
        """
        p, n = self.history, self.num_nodes
        removal = np.zeros((p, n), dtype=bool)
        affected = np.zeros(n, dtype=bool)
        if condition.family == "clean":
            return removal, affected
        if condition.family == "iid":
            removal = uniforms(key, p * n).reshape(p, n) < condition.rate
            return removal, affected
        if condition.family == "tt":
            count = config.round_half_up(condition.fraction * n)
            chosen = np.argsort(uniforms(key, n), kind="stable")[:count]
            removal[p - condition.steps:, chosen] = True
            affected[chosen] = True
            return removal, affected
        if condition.family == "gc":
            anchor = min(int(uniforms(key, 1)[0] * n), n - 1)
            cluster = self.order[anchor, :condition.size]
            removal[:, cluster] = True
            affected[cluster] = True
            return removal, affected
        raise ValueError(f"unknown condition family {condition.family}")

    def batch(self, condition: Condition, keys: list[tuple[int, ...]]) -> tuple[np.ndarray, np.ndarray]:
        """Stacked removal masks (windows, history, sensors) and affected sensors (windows, sensors)."""
        pairs = [self.window(condition, key) for key in keys]
        return np.stack([r for r, _ in pairs]), np.stack([a for _, a in pairs])


def selection_assignment(num_windows: int, num_conditions: int = 9) -> np.ndarray:
    """Condition position (0..num_conditions-1) of each selection window, in time order.

    Window j receives the controlled condition j mod num_conditions, so each
    condition covers the selection interval evenly and the first conditions
    receive one extra window when the count does not divide evenly.
    """
    return np.arange(num_windows) % num_conditions


def epoch_order(seed: int, epoch: int, count: int) -> np.ndarray:
    """Permutation of training windows for one seed and epoch."""
    return np.argsort(uniforms((DOMAIN_ORDER, seed, epoch), count), kind="stable")


def batch_condition(seed: int, epoch: int, batch_index: int, probabilities) -> int:
    """Index of the condition drawn for one minibatch from the curriculum probabilities."""
    cumulative = np.cumsum(np.asarray(probabilities, dtype=np.float64))
    u = uniforms((DOMAIN_SCENARIO, seed, epoch, batch_index), 1)[0] * cumulative[-1]
    return int(min(np.searchsorted(cumulative, u, side="right"), len(cumulative) - 1))
