"""Speed series, native availability, calendar encodings, partitions and per-sensor normalization."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np

from . import config


@dataclass
class SpeedSeries:
    """A traffic-speed series with time stamps, sensor identifiers and optional coordinates.

    speed has shape (steps, sensors). A cell is natively available when its value
    is finite and positive, which is the validity convention of the distributed
    benchmark files.
    """

    name: str
    speed: np.ndarray
    timestamps: np.ndarray
    sensor_ids: list[str]
    latitude: np.ndarray | None = None
    longitude: np.ndarray | None = None
    native: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.speed = np.asarray(self.speed, dtype=np.float32)
        if self.speed.ndim != 2:
            raise ValueError("speed must have shape (steps, sensors)")
        if len(self.timestamps) != self.speed.shape[0]:
            raise ValueError("timestamps and speed rows differ in length")
        if len(self.sensor_ids) != self.speed.shape[1]:
            raise ValueError("sensor_ids and speed columns differ in length")
        self.native = np.isfinite(self.speed) & (self.speed > 0)

    @property
    def steps(self) -> int:
        return self.speed.shape[0]

    @property
    def num_nodes(self) -> int:
        return self.speed.shape[1]


def _label(value) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value.item() if hasattr(value, "item") else value)


def read_pandas_hdf(path: Path, key: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Read a single-block frame stored by pandas in fixed HDF5 format using h5py only.

    Returns the values with shape (rows, columns), the row time stamps and the
    column labels as strings.
    """
    with h5py.File(path, "r") as handle:
        if key not in handle:
            raise KeyError(f"{path} has no group '{key}'; groups present: {list(handle.keys())}")
        group = handle[key]
        if "table" in group:
            raise ValueError(f"{path}: table-format HDF5 is not supported; expected pandas fixed format")
        if "block1_values" in group:
            raise ValueError(f"{path}: expected a single value block under '{key}'")
        values = np.asarray(group["block0_values"][()])
        items = [_label(v) for v in group["block0_items"][()]]
        columns = [_label(v) for v in group["axis0"][()]]
        index = np.asarray(group["axis1"][()])
    if values.shape == (len(index), len(items)):
        pass
    elif values.shape == (len(items), len(index)):
        values = values.T
    else:
        raise ValueError(f"{path}: value block shape {values.shape} does not match the axes")
    if items != columns:
        position = {name: i for i, name in enumerate(items)}
        values = values[:, [position[name] for name in columns]]
    timestamps = index.astype("datetime64[ns]")
    return values, timestamps, columns


def read_locations(path: Path, sensor_ids: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Latitude and longitude for each sensor, in the column order of the speed series.

    Accepts the two layouts of the distributed location files: three columns
    (sensor_id, latitude, longitude) without a header, or four columns
    (index, sensor_id, latitude, longitude) with a header.
    """
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            parts = [p.strip() for p in line.strip().split(",")]
            if len(parts) < 3:
                continue
            try:
                lat, lon = float(parts[-2]), float(parts[-1])
            except ValueError:
                continue
            rows.append((parts[-3], lat, lon))
    lookup = {sensor: (lat, lon) for sensor, lat, lon in rows}
    missing = [s for s in sensor_ids if s not in lookup]
    if missing:
        raise ValueError(f"{path}: no coordinates for sensors {missing[:5]}")
    latitude = np.array([lookup[s][0] for s in sensor_ids], dtype=np.float64)
    longitude = np.array([lookup[s][1] for s in sensor_ids], dtype=np.float64)
    return latitude, longitude


def load_dataset(name: str, data_dir: Path) -> SpeedSeries:
    """Load a benchmark speed series and its sensor coordinates from data_dir."""
    spec = config.DATASETS[name]
    values, timestamps, sensor_ids = read_pandas_hdf(Path(data_dir) / spec["h5_file"], spec["h5_key"])
    if values.shape != (spec["steps"], spec["nodes"]):
        raise ValueError(f"{name}: expected shape {(spec['steps'], spec['nodes'])}, found {values.shape}")
    latitude, longitude = read_locations(Path(data_dir) / spec["locations_file"], sensor_ids)
    return SpeedSeries(name, values, timestamps, sensor_ids, latitude, longitude)


def calendar_features(timestamps: np.ndarray) -> np.ndarray:
    """Sine and cosine encodings of time of day and time of week, shape (steps, 4)."""
    stamps = np.asarray(timestamps).astype("datetime64[m]")
    days = stamps.astype("datetime64[D]")
    minute_of_day = (stamps - days).astype(np.int64)
    day_phase = minute_of_day / 1440.0
    weekday = (days.astype(np.int64) + 3) % 7  # Monday = 0; 1970-01-01 was a Thursday
    week_phase = (weekday + day_phase) / 7.0
    angle_day = 2.0 * np.pi * day_phase
    angle_week = 2.0 * np.pi * week_phase
    return np.stack(
        [np.sin(angle_day), np.cos(angle_day), np.sin(angle_week), np.cos(angle_week)], axis=1
    ).astype(np.float32)


SLOTS_PER_WEEK = 7 * 1440 // config.STEP_MINUTES
SLOTS_PER_DAY = 1440 // config.STEP_MINUTES


def week_slots(timestamps: np.ndarray) -> np.ndarray:
    """Five-minute slot of the week of each time stamp, Monday 00:00 being slot 0."""
    stamps = np.asarray(timestamps).astype("datetime64[m]")
    days = stamps.astype("datetime64[D]")
    minute_of_day = (stamps - days).astype(np.int64)
    weekday = (days.astype(np.int64) + 3) % 7
    return ((weekday * 1440 + minute_of_day) // config.STEP_MINUTES).astype(np.int16)


def slot_profile(series: SpeedSeries, slots: np.ndarray, train_end: int) -> np.ndarray:
    """Mean natively observed training speed of every sensor in each weekly slot, shape (slots, sensors).

    A weekly slot without a training observation takes the sensor's mean for the
    same slot of the day, and failing that the sensor's training mean.
    """
    valid = series.native[:train_end]
    values = np.where(valid, series.speed[:train_end], 0.0).astype(np.float64)
    index = slots[:train_end].astype(np.int64)
    n = series.num_nodes
    week_sum = np.zeros((SLOTS_PER_WEEK, n))
    week_count = np.zeros((SLOTS_PER_WEEK, n))
    np.add.at(week_sum, index, values)
    np.add.at(week_count, index, valid.astype(np.float64))
    day_sum = week_sum.reshape(7, SLOTS_PER_DAY, n).sum(axis=0)
    day_count = week_count.reshape(7, SLOTS_PER_DAY, n).sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        week_mean = week_sum / week_count
        day_mean = np.tile(day_sum / day_count, (7, 1))
    overall = values.sum(axis=0) / valid.sum(axis=0)
    profile = np.where(week_count > 0, week_mean, np.where(np.tile(day_count, (7, 1)) > 0, day_mean, overall[None, :]))
    return profile


def native_gap(native: np.ndarray, cap: int = config.GAP_CAP_STEPS) -> np.ndarray:
    """Consecutive natively unavailable steps ending at each step, capped at cap."""
    steps, nodes = native.shape
    gap = np.zeros((steps, nodes), dtype=np.int16)
    run = np.zeros(nodes, dtype=np.int32)
    for t in range(steps):
        run = np.where(native[t], 0, np.minimum(cap, run + 1))
        gap[t] = run
    return gap


def partition_bounds(steps: int) -> dict[str, tuple[int, int]]:
    """Chronological train, selection, calibration and test row intervals."""
    a, b, c = (p * steps // 100 for p in config.PARTITION_PERCENT)
    return {"train": (0, a), "selection": (a, b), "calibration": (b, c), "test": (c, steps)}


def window_starts(bounds: tuple[int, int], history: int = config.HISTORY_STEPS,
                  horizon: int = config.HORIZON_STEPS) -> np.ndarray:
    """Forecast origins whose complete target lies inside the interval.

    A window with origin t uses rows [t - history, t) as input and rows
    [t, t + horizon) as target. Input rows may precede the interval.
    """
    low, high = bounds
    first = max(low, history)
    last = high - horizon
    return np.arange(first, last + 1, dtype=np.int64)


def sensor_statistics(series: SpeedSeries, train_end: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-sensor mean and standard deviation of natively observed training values."""
    values = np.where(series.native[:train_end], series.speed[:train_end], np.nan).astype(np.float64)
    if np.any(np.all(np.isnan(values), axis=0)):
        raise ValueError("a sensor has no natively observed training value")
    return np.nanmean(values, axis=0), np.nanstd(values, axis=0)


@dataclass
class PreparedSeries:
    """Arrays shared by every model: standardized speeds, availability, gaps and calendar.

    slot is the weekly five-minute slot of each step and profile the standardized
    training-partition mean speed of each sensor in each slot (slot_profile),
    used as the fallback of the causal fill.
    """

    series: SpeedSeries
    mean: np.ndarray
    std: np.ndarray
    standardized: np.ndarray
    raw: np.ndarray
    gap: np.ndarray
    calendar: np.ndarray
    bounds: dict[str, tuple[int, int]]
    slot: np.ndarray
    profile: np.ndarray

    @property
    def native(self) -> np.ndarray:
        return self.series.native

    @property
    def num_nodes(self) -> int:
        return self.series.num_nodes

    def windows(self, partition: str) -> np.ndarray:
        return window_starts(self.bounds[partition])


def prepare(series: SpeedSeries) -> PreparedSeries:
    """Fit normalization on the training interval and build the shared arrays."""
    bounds = partition_bounds(series.steps)
    mean, std = sensor_statistics(series, bounds["train"][1])
    scale = (std + config.NORM_EPS).astype(np.float64)
    standardized = np.where(series.native, (series.speed - mean) / scale, 0.0).astype(np.float32)
    raw = np.where(series.native, series.speed, 0.0).astype(np.float32)
    slots = week_slots(series.timestamps)
    profile = ((slot_profile(series, slots, bounds["train"][1]) - mean) / scale).astype(np.float32)
    return PreparedSeries(
        series=series,
        mean=mean.astype(np.float32),
        std=std.astype(np.float32),
        standardized=standardized,
        raw=raw,
        gap=native_gap(series.native),
        calendar=calendar_features(series.timestamps),
        bounds=bounds,
        slot=slots,
        profile=profile,
    )


def synthetic_series(name: str = "synthetic", steps: int = 52116, nodes: int = 325,
                     seed: int = 0) -> SpeedSeries:
    """A random speed series with benchmark-like shape, used for timing and tests."""
    rng = np.random.default_rng(seed)
    start = np.datetime64("2017-01-01T00:00")
    timestamps = start + np.arange(steps) * np.timedelta64(config.STEP_MINUTES, "m")
    minute = (np.arange(steps) * config.STEP_MINUTES) % 1440
    daily = 8.0 * np.cos(2 * np.pi * (minute - 17 * 60) / 1440.0)
    base = rng.uniform(55, 68, size=nodes)
    speed = base[None, :] - np.clip(daily, 0, None)[:, None] + rng.normal(0, 2.0, size=(steps, nodes))
    speed[rng.random((steps, nodes)) < 3e-5] = 0.0
    latitude = rng.uniform(37.25, 37.45, size=nodes)
    longitude = rng.uniform(-122.05, -121.80, size=nodes)
    ids = [str(400000 + i) for i in range(nodes)]
    return SpeedSeries(name, speed.astype(np.float32), timestamps, ids, latitude, longitude)
