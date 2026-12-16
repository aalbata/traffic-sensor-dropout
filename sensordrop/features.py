"""Assembly of failure-aware model inputs, future calendar features and targets for a set of windows."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from . import config
from .data import PreparedSeries


@dataclass
class Batch:
    """Tensors for one set of forecast windows.

    x                (B, P, N, 7) masked standardized speed, effective availability,
                     normalized elapsed gap, and day and week sine and cosine
    future_calendar  (B, H, 4) calendar encodings of the target steps
    target           (B, H, N) standardized targets, zero where not natively valid
    target_raw       (B, H, N) raw target speeds, zero where not natively valid
    target_valid     (B, H, N) native validity of the targets
    removed          (B, P, N) natively observed history cells removed by the condition
    history_native   (B, P, N) standardized native history, zero where natively missing
    fallback         (B, P, N) standardized training mean speed of each history cell's
                     weekly slot, the fallback value of the causal fill
    """

    x: torch.Tensor
    future_calendar: torch.Tensor
    target: torch.Tensor
    target_raw: torch.Tensor
    target_valid: torch.Tensor
    removed: torch.Tensor
    history_native: torch.Tensor
    fallback: torch.Tensor

    def to(self, device) -> "Batch":
        return Batch(*(getattr(self, f).to(device, non_blocking=True) for f in self.__dataclass_fields__))


def build_batch(prepared: PreparedSeries, origins: np.ndarray, removal: np.ndarray | None,
                history: int = config.HISTORY_STEPS, horizon: int = config.HORIZON_STEPS,
                gap_cap: int = config.GAP_CAP_STEPS, gap_before: np.ndarray | None = None) -> Batch:
    """Build model inputs for the windows starting at origins under a removal mask.

    An origin is the index of the first target step, t+1 in the notation of the
    paper, so the history of a window covers steps origin-history to origin-1.
    removal has shape (B, P, N) or is None for clean history. Removal is applied
    only to natively observed cells. The elapsed gap starts from the gap at the
    step before the window and counts both native and removed cells. That gap is
    read from gap_before, an array over all steps of the series, which defaults
    to the native gap; outages generated on the continuous series supply the gap
    of the series with the outages applied.
    """
    origins = np.asarray(origins, dtype=np.int64)
    b, n = len(origins), prepared.num_nodes
    hist_idx = origins[:, None] + np.arange(-history, 0)[None, :]
    fut_idx = origins[:, None] + np.arange(horizon)[None, :]

    native_hist = prepared.native[hist_idx]
    removed = np.zeros_like(native_hist) if removal is None else (removal & native_hist)
    available = native_hist & ~removed
    z_hist = prepared.standardized[hist_idx]
    masked = np.where(available, z_hist, 0.0).astype(np.float32)

    source = prepared.gap if gap_before is None else gap_before
    before = origins - history - 1
    gap = np.where(before[:, None] >= 0, source[np.maximum(before, 0)], 0).astype(np.int32)
    gaps = np.empty((b, history, n), dtype=np.float32)
    for step in range(history):
        gap = np.where(available[:, step], 0, np.minimum(gap_cap, gap + 1))
        gaps[:, step] = gap
    gaps /= float(gap_cap)

    calendar_hist = np.broadcast_to(prepared.calendar[hist_idx][:, :, None, :], (b, history, n, 4))
    x = np.concatenate(
        [masked[..., None], available[..., None].astype(np.float32), gaps[..., None], calendar_hist], axis=-1
    )

    return Batch(
        x=torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)),
        future_calendar=torch.from_numpy(np.ascontiguousarray(prepared.calendar[fut_idx])),
        target=torch.from_numpy(np.ascontiguousarray(prepared.standardized[fut_idx])),
        target_raw=torch.from_numpy(np.ascontiguousarray(prepared.raw[fut_idx])),
        target_valid=torch.from_numpy(np.ascontiguousarray(prepared.native[fut_idx])),
        removed=torch.from_numpy(np.ascontiguousarray(removed)),
        history_native=torch.from_numpy(np.ascontiguousarray(np.where(native_hist, z_hist, 0.0), dtype=np.float32)),
        fallback=torch.from_numpy(np.ascontiguousarray(prepared.profile[prepared.slot[hist_idx]])),
    )
