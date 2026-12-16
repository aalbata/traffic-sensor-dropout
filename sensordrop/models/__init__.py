"""Model registry."""
from __future__ import annotations

import numpy as np

from ..graphs import random_walk
from .common import count_parameters
from .dcrnn import Dcrnn
from .far_gf_rc import FarGfRc
from .fill import FillGraphWaveNet, causal_fill
from .graph_wavenet import GraphWaveNet
from .sensor_baselines import MaskedSensorGru

MODEL_NAMES = ("far-gf-rc", "ms-gru", "graph-wavenet", "dcrnn", "fill-gwn")


def build_model(name: str, num_nodes: int, physical_support: np.ndarray, road_adjacency: np.ndarray,
                seed: int = 0, **options):
    """Instantiate a model by name with the graphs it uses."""
    if name == "far-gf-rc":
        return FarGfRc(num_nodes, physical_support, **options)
    if name == "ms-gru":
        return MaskedSensorGru(**options)
    if name == "graph-wavenet":
        supports = [random_walk(road_adjacency), random_walk(road_adjacency.T)]
        return GraphWaveNet(num_nodes, supports, **options)
    if name == "dcrnn":
        return Dcrnn(num_nodes, road_adjacency, seed=seed, **options)
    if name == "fill-gwn":
        supports = [random_walk(road_adjacency), random_walk(road_adjacency.T)]
        return FillGraphWaveNet(num_nodes, supports, **options)
    raise ValueError(f"unknown model {name}; choose from {MODEL_NAMES}")


__all__ = ["MODEL_NAMES", "build_model", "causal_fill", "count_parameters", "Dcrnn", "FarGfRc", "FillGraphWaveNet",
           "GraphWaveNet", "MaskedSensorGru"]
