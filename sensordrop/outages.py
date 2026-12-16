"""Persistent sensor outages generated on the continuous series, for evaluation only.

Each sensor alternates independently between operating and out-of-service
periods. Out-of-service durations are drawn with replacement from a pool of
observed gap lengths (natural_durations); operating periods are geometric, with
the mean set so that the long-run share of sensor time out of service equals
the level's share. The process starts in its stationary state, so the
out-of-service share is the same at every step. Windows are formed after the
outages are applied: removed history cells are the out-of-service cells that
are natively available, and the elapsed gap counts out-of-service time before
the window as well.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import config, masks
from .data import SpeedSeries, native_gap

DOMAIN_PERSISTENT = 7
MIN_GAP_STEPS = 3


@dataclass(frozen=True)
class OutageLevel:
    """One persistent-outage level; share None means the share of the duration pool's own gaps."""

    name: str
    code: int
    share: float | None


LEVELS = (
    OutageLevel("Persistent-nat", 11, None),
    OutageLevel("Persistent-10", 12, 0.10),
    OutageLevel("Persistent-30", 13, 0.30),
)


def natural_durations(series: SpeedSeries, train_end: int, min_length: int = MIN_GAP_STEPS) -> tuple[np.ndarray, float]:
    """Sorted lengths of individual sensor gaps in the training partition, and their share of sensor time.

    Steps at which every sensor is missing (network-wide gaps in data
    collection) are removed from the time axis first; gaps cut by the
    partition ends are dropped, and only gaps of at least min_length steps are
    kept. The share is the number of steps in the kept gaps divided by the
    number of sensor steps that remain after the removal.
    """
    missing = ~series.native[:train_end]
    missing = missing[~missing.all(axis=1)]
    steps, nodes = missing.shape
    lengths = []
    for j in range(nodes):
        change = np.diff(np.concatenate(([0], missing[:, j].astype(np.int8), [0])))
        starts, ends = np.flatnonzero(change == 1), np.flatnonzero(change == -1)
        inner = (starts > 0) & (ends < steps)
        run = (ends - starts)[inner]
        lengths.append(run[run >= min_length])
    pool = np.sort(np.concatenate(lengths)).astype(np.int64)
    if pool.size == 0:
        raise ValueError(f"{series.name}: no gap of at least {min_length} steps in the training partition")
    return pool, float(pool.sum() / (steps * nodes))


def _geometric(u: float, probability: float) -> int:
    """Geometric variate on 1, 2, ... with the given per-step probability, from a uniform in [0, 1)."""
    return max(1, int(np.ceil(np.log1p(-u) / np.log1p(-probability))))


class OutageGenerator:
    """Draws out-of-service indicators for a network from a pool of gap durations."""

    def __init__(self, durations: np.ndarray, natural_share: float, num_nodes: int):
        self.durations = np.sort(np.asarray(durations, dtype=np.int64))
        if self.durations.size == 0 or self.durations.min() < 1:
            raise ValueError("durations must be positive gap lengths")
        self.cumulative = np.cumsum(self.durations)
        self.mean_duration = float(self.durations.mean())
        self.natural_share = natural_share
        self.num_nodes = num_nodes

    def share(self, level: OutageLevel) -> float:
        share = self.natural_share if level.share is None else level.share
        if not 0.0 < share < 1.0:
            raise ValueError(f"{level.name}: out-of-service share must lie in (0, 1), got {share}")
        return share

    def mean_operating(self, level: OutageLevel) -> float:
        """Mean operating period in steps that gives the level's long-run share."""
        share = self.share(level)
        return self.mean_duration * (1.0 - share) / share

    def series(self, level: OutageLevel, protocol_seed: int, length: int) -> np.ndarray:
        """Out-of-service indicator of shape (length, sensors), True where a sensor is out of service."""
        share = self.share(level)
        failure = 1.0 / self.mean_operating(level)
        n_pool = self.durations.size
        # Every operating period lasts at least one step and every outage at least
        # the shortest pooled duration, which bounds the number of cycles.
        budget = 3 + 2 * (length // (1 + int(self.durations[0])) + 2)
        out = np.zeros((length, self.num_nodes), dtype=bool)
        for j in range(self.num_nodes):
            u = masks.uniforms((DOMAIN_PERSISTENT, protocol_seed, level.code, j), budget)
            t = 0
            if u[0] < share:
                # Stationary start inside an outage: a length-biased duration and a uniform position in it.
                pick = min(int(np.searchsorted(self.cumulative, u[1] * self.cumulative[-1], side="right")), n_pool - 1)
                total = int(self.durations[pick])
                remaining = total - min(int(u[2] * total), total - 1)
                out[:remaining, j] = True
                t = remaining
            k = 3
            while t < length:
                t += _geometric(u[k], failure)
                k += 1
                if t >= length:
                    break
                duration = int(self.durations[min(int(u[k] * n_pool), n_pool - 1)])
                k += 1
                out[t:t + duration, j] = True
                t += duration
                if k + 2 > budget:
                    raise RuntimeError("random-number budget exhausted")
        return out


@dataclass
class OutageDraw:
    """Out-of-service indicator for the rows [start, start + len(out)) and the elapsed gap of the series with it applied."""

    level: OutageLevel
    protocol_seed: int
    start: int
    out: np.ndarray
    gap_before: np.ndarray

    def removal(self, origins: np.ndarray, history: int = config.HISTORY_STEPS) -> np.ndarray:
        """Removal masks (windows, history, sensors) for the windows starting at origins."""
        rows = np.asarray(origins, dtype=np.int64)[:, None] + np.arange(-history, 0)[None, :] - self.start
        if rows.min() < 0 or rows.max() >= len(self.out):
            raise ValueError("window outside the generated outage interval")
        return self.out[rows]


def draw_for_windows(generator: OutageGenerator, level: OutageLevel, protocol_seed: int, native: np.ndarray,
                     native_gap_all: np.ndarray, origins: np.ndarray, history: int = config.HISTORY_STEPS,
                     gap_cap: int = config.GAP_CAP_STEPS) -> OutageDraw:
    """Generate one outage draw covering the history rows of the given windows.

    An origin is the index of the first target step, t+1 in the notation of the
    paper, so origin - history - 1 - gap_cap is the step t-P-G.
    The generated interval starts gap_cap steps before the step preceding the
    first history row, so the elapsed gap entering every window is exact under
    its cap. gap_before is the native gap array with the generated interval
    replaced by the gap of the series with the outages applied.
    """
    origins = np.asarray(origins, dtype=np.int64)
    start = int(origins.min()) - history - 1 - gap_cap
    stop = int(origins.max())
    if start < 0:
        raise ValueError("windows start too early for an exact elapsed gap")
    out = generator.series(level, protocol_seed, stop - start)
    effective = native[start:stop] & ~out
    gap_before = native_gap_all.copy()
    gap_before[start:stop] = native_gap(effective, gap_cap)
    return OutageDraw(level, protocol_seed, start, out, gap_before)
