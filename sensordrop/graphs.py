"""Sensor graphs: Haversine nearest-neighbor support, road-network adjacency and transition matrices."""
from __future__ import annotations

from pathlib import Path

import numpy as np

EARTH_RADIUS_KM = 6371.0088


def haversine_km(latitude: np.ndarray, longitude: np.ndarray) -> np.ndarray:
    """Pairwise great-circle distances in kilometres."""
    lat = np.radians(np.asarray(latitude, dtype=np.float64))
    lon = np.radians(np.asarray(longitude, dtype=np.float64))
    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]
    a = np.sin(dlat / 2) ** 2 + np.cos(lat)[:, None] * np.cos(lat)[None, :] * np.sin(dlon / 2) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def neighbor_order(distance: np.ndarray) -> np.ndarray:
    """For each sensor, all sensors sorted by distance, the sensor itself first.

    Ties are broken by sensor index, so co-located sensors keep a fixed order.
    """
    d = np.array(distance, dtype=np.float64)
    np.fill_diagonal(d, -1.0)
    return np.argsort(d, axis=1, kind="stable")


def physical_support(distance: np.ndarray, k: int) -> np.ndarray:
    """Row-normalized Gaussian kernel over the symmetric k-nearest-neighbor graph.

    The bandwidth of sensor i is its distance to its k-th nearest neighbor. An
    edge (i, j) exists when j is among the k nearest neighbors of i or i is
    among those of j; its weight is exp(-h_ij^2 / (eta_i eta_j)). Self-loops have
    weight one before row normalization.
    """
    n = distance.shape[0]
    order = neighbor_order(distance)
    knn = order[:, 1:k + 1]
    eta = np.maximum(distance[np.arange(n), order[:, k]], 1e-3)
    linked = np.zeros((n, n), dtype=bool)
    linked[np.repeat(np.arange(n), k), knn.ravel()] = True
    linked |= linked.T
    weight = np.exp(-(distance ** 2) / (eta[:, None] * eta[None, :]))
    support = np.where(linked, weight, 0.0)
    np.fill_diagonal(support, 1.0)
    return (support / support.sum(axis=1, keepdims=True)).astype(np.float32)


def road_adjacency(distances_csv: Path, sensor_ids: list[str], normalized_k: float = 0.1) -> np.ndarray:
    """Thresholded Gaussian kernel of road-network distances.

    Follows the construction distributed with the benchmark: distances between
    listed sensor pairs are scaled by their standard deviation, passed through
    exp(-d^2) and entries below normalized_k are set to zero.
    """
    index = {sensor: i for i, sensor in enumerate(sensor_ids)}
    n = len(sensor_ids)
    dist = np.full((n, n), np.inf)
    with open(distances_csv, encoding="utf-8") as handle:
        for line in handle:
            parts = [p.strip() for p in line.strip().split(",")]
            if len(parts) != 3:
                continue
            source, target, cost = parts
            if source in index and target in index:
                try:
                    dist[index[source], index[target]] = float(cost)
                except ValueError:
                    continue
    finite = dist[np.isfinite(dist)]
    if finite.size == 0:
        raise ValueError(f"{distances_csv}: no distances between listed sensors")
    adjacency = np.exp(-np.square(dist / finite.std()))
    adjacency[adjacency < normalized_k] = 0.0
    return adjacency.astype(np.float32)


def random_walk(adjacency: np.ndarray) -> np.ndarray:
    """Row-normalized transition matrix D^-1 A; rows without edges stay zero."""
    degree = adjacency.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        transition = np.where(degree > 0, adjacency / degree, 0.0)
    return transition.astype(np.float32)


def synthetic_road_adjacency(distance: np.ndarray, neighbors: int = 7) -> np.ndarray:
    """A directed nearest-neighbor adjacency with benchmark-like density, for timing."""
    n = distance.shape[0]
    order = neighbor_order(distance)
    adjacency = np.zeros((n, n), dtype=np.float32)
    rows = np.repeat(np.arange(n), neighbors)
    cols = order[:, 1:neighbors + 1].ravel()
    adjacency[rows, cols] = np.exp(-np.square(distance[rows, cols] / distance.std()))
    np.fill_diagonal(adjacency, 1.0)
    return adjacency
