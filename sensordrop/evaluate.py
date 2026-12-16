"""Evaluation of models on a set of windows under one condition and mask draw.

Errors are accumulated on the original speed scale over natively valid target
cells, per forecast lead and per sensor, and separately for three sensor groups
whose meaning depends on the condition:
  geographic-cluster failure  the failed cluster, its boundary (non-failed
                              sensors among the physical nearest neighbors of a
                              failed sensor) and the unaffected rest;
  temporal-tail failure       the failed subset and the rest (group 1 empty);
  clean history and persistent outages
                              sensors whose latest history value is unavailable,
                              sensors with an earlier unavailable value only, and
                              fully observed sensors;
  independent dropout         no groups.
Each batch of inputs is built once and given to every model of a call, and the
sums are accumulated in double precision on the device of the models.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch

from . import config, masks
from .config import Condition
from .data import PreparedSeries
from .features import build_batch

GROUPS = ("failed", "boundary", "unaffected")


@dataclass
class ErrorSums:
    """Error sums with shape (H, N) and per-group sums with shape (3, H).

    group_sq is None when a file was written before squared errors were summed per group.
    """

    abs_error: np.ndarray
    sq_error: np.ndarray
    ape: np.ndarray
    target: np.ndarray
    count: np.ndarray
    group_abs: np.ndarray
    group_count: np.ndarray
    group_sq: np.ndarray | None = None

    @classmethod
    def zeros(cls, horizon: int, nodes: int) -> "ErrorSums":
        z = lambda *s: np.zeros(s, dtype=np.float64)  # noqa: E731
        return cls(z(horizon, nodes), z(horizon, nodes), z(horizon, nodes), z(horizon, nodes), z(horizon, nodes),
                   z(len(GROUPS), horizon), z(len(GROUPS), horizon), z(len(GROUPS), horizon))

    def summary(self) -> dict[str, float]:
        n = self.count.sum()
        mae = self.abs_error.sum() / n
        return {
            "mae": float(mae),
            "rmse": float(np.sqrt(self.sq_error.sum() / n)),
            "mape": float(100.0 * self.ape.sum() / n),
            "wmape": float(100.0 * self.abs_error.sum() / self.target.sum()),
            "cells": int(n),
        }

    def save(self, path) -> None:
        np.savez_compressed(path, **{k: v for k, v in self.__dict__.items() if v is not None})

    @classmethod
    def load(cls, path) -> "ErrorSums":
        loaded = np.load(path)
        return cls(**{k: loaded[k] for k in loaded.files})


class _DeviceSums:
    """The fields of ErrorSums as double-precision tensors on one device."""

    def __init__(self, horizon: int, nodes: int, device):
        z = lambda *s: torch.zeros(s, dtype=torch.float64, device=device)  # noqa: E731
        self.fields = {"abs_error": z(horizon, nodes), "sq_error": z(horizon, nodes), "ape": z(horizon, nodes),
                       "target": z(horizon, nodes), "count": z(horizon, nodes),
                       "group_abs": z(len(GROUPS), horizon), "group_count": z(len(GROUPS), horizon),
                       "group_sq": z(len(GROUPS), horizon)}

    def add(self, forecast: torch.Tensor, target: torch.Tensor, valid: torch.Tensor, groups: torch.Tensor | None) -> None:
        f = self.fields
        error = torch.where(valid, forecast - target, 0.0)
        abs_error = error.abs()
        f["abs_error"] += abs_error.sum(dim=0)
        f["sq_error"] += (error * error).sum(dim=0)
        f["ape"] += torch.where(valid, abs_error / torch.where(valid, target, 1.0), 0.0).sum(dim=0)
        f["target"] += torch.where(valid, target, 0.0).sum(dim=0)
        f["count"] += valid.sum(dim=0)
        if groups is not None:
            for g in range(len(GROUPS)):
                member = (groups == g)[:, None, :] & valid
                f["group_abs"][g] += torch.where(member, abs_error, 0.0).sum(dim=(0, 2))
                f["group_count"][g] += member.sum(dim=(0, 2))
                f["group_sq"][g] += torch.where(member, error * error, 0.0).sum(dim=(0, 2))

    def to_numpy(self) -> ErrorSums:
        return ErrorSums(**{k: v.cpu().numpy() for k, v in self.fields.items()})


def sensor_groups(condition: Condition, affected: np.ndarray, near: np.ndarray) -> np.ndarray:
    """Group index (0 failed, 1 boundary, 2 unaffected) of every sensor in each window, shape (B, N)."""
    groups = np.full(affected.shape, 2, dtype=np.int8)
    if condition.family == "gc":
        for w in range(affected.shape[0]):
            failed = np.flatnonzero(affected[w])
            boundary = np.zeros(affected.shape[1], dtype=bool)
            boundary[near[failed].ravel()] = True
            groups[w, boundary & ~affected[w]] = 1
    groups[affected] = 0
    return groups


def availability_groups(available: torch.Tensor) -> torch.Tensor:
    """Group index per window and sensor from history availability (B, P, N).

    0 the latest history value is unavailable, 1 an earlier value is unavailable
    but the latest is available, 2 every history value is available.
    """
    groups = torch.full((available.shape[0], available.shape[2]), 2, dtype=torch.int8, device=available.device)
    groups[~available.all(dim=1)] = 1
    groups[~available[:, -1, :]] = 0
    return groups


def destandardize(prediction: torch.Tensor, prepared: PreparedSeries) -> torch.Tensor:
    scale = torch.as_tensor(prepared.std + config.NORM_EPS, dtype=prediction.dtype, device=prediction.device)
    mean = torch.as_tensor(prepared.mean, dtype=prediction.dtype, device=prediction.device)
    return prediction * scale + mean


# A removal source returns, for the windows origins[start:stop], the removal
# masks (or None for clean history) and the affected sensors (or None).
RemovalSource = Callable[[int, int], "tuple[np.ndarray | None, np.ndarray | None]"]


def window_removals(condition: Condition, generator: masks.RemovalGenerator,
                    keys: list[tuple[int, ...]]) -> RemovalSource:
    """Removal source for a window-level condition with one mask key per window."""
    def source(start: int, stop: int):
        if condition.family == "clean":
            return None, None
        return generator.batch(condition, keys[start:stop])
    return source


def group_rule(condition: Condition) -> str:
    """How sensors are grouped under a window-level condition (see the module description)."""
    if condition.family in ("gc", "tt"):
        return "affected"
    if condition.family == "clean":
        return "availability"
    return "none"


@torch.inference_mode()
def evaluate_many(models: list, prepared: PreparedSeries, origins: np.ndarray, source: RemovalSource, rule: str,
                  condition: Condition | None = None, near: np.ndarray | None = None, batch_size: int = 64,
                  device: str = "cpu", gap_before: np.ndarray | None = None) -> list[ErrorSums]:
    """Accumulate original-scale errors of several models on the same inputs.

    rule is "affected" (groups from the affected sensors of a GC or TT
    condition, which needs condition and near), "availability" (groups from the
    history availability) or "none".
    """
    if rule not in ("affected", "availability", "none"):
        raise ValueError(f"unknown group rule {rule}")
    for model in models:
        model.eval()
    sums = [_DeviceSums(config.HORIZON_STEPS, prepared.num_nodes, device) for _ in models]
    for start in range(0, len(origins), batch_size):
        stop = min(start + batch_size, len(origins))
        removal, affected = source(start, stop)
        batch = build_batch(prepared, origins[start:stop], removal, gap_before=gap_before).to(device)
        target = batch.target_raw.double()
        valid = batch.target_valid
        if rule == "affected":
            groups = torch.from_numpy(sensor_groups(condition, affected, near)).to(device)
        elif rule == "availability":
            groups = availability_groups(batch.x[..., 1] > 0.5)
        else:
            groups = None
        for model, acc in zip(models, sums):
            prediction = model(batch.x, batch.future_calendar, fallback=batch.fallback)["prediction"]
            acc.add(destandardize(prediction, prepared).double(), target, valid, groups)
    return [acc.to_numpy() for acc in sums]


def evaluate(model, prepared: PreparedSeries, origins: np.ndarray, condition: Condition,
             generator: masks.RemovalGenerator, keys: list[tuple[int, ...]], near: np.ndarray,
             batch_size: int = 64, device: str = "cpu", groups: bool = True) -> ErrorSums:
    """Accumulate original-scale errors of one model under a window-level condition and its mask keys."""
    rule = group_rule(condition) if groups else "none"
    return evaluate_many([model], prepared, origins, window_removals(condition, generator, keys), rule,
                         condition, near, batch_size, device)[0]
