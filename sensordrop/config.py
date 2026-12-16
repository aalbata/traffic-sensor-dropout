"""Fixed study settings: datasets, partitions, failure conditions, curriculum and training budget."""
from __future__ import annotations

from dataclasses import dataclass

HISTORY_STEPS = 12
HORIZON_STEPS = 12
STEP_MINUTES = 5
GAP_CAP_STEPS = 288
NORM_EPS = 1e-6

# Chronological partition cut points as percentages of the series length:
# train [0, 70%), selection [70%, 75%), calibration [75%, 80%), test [80%, 100%).
PARTITION_PERCENT = (70, 75, 80)

DATASETS = {
    "pems-bay": {
        "h5_file": "pems-bay.h5",
        "h5_key": "speed",
        "locations_file": "graph_sensor_locations_bay.csv",
        "distances_file": "distances_bay_2017.csv",
        "nodes": 325,
        "steps": 52116,
    },
    "metr-la": {
        "h5_file": "metr-la.h5",
        "h5_key": "df",
        "locations_file": "graph_sensor_locations.csv",
        "distances_file": "distances_la_2012.csv",
        "nodes": 207,
        "steps": 34272,
    },
}

# Geographic-cluster sizes are defined for the 325-sensor network and scaled to
# other networks in proportion to their sensor count.
REFERENCE_NODES = 325
REFERENCE_CLUSTER_SIZES = (8, 16, 32)
PHYSICAL_NEIGHBORS = 4

TRAINING_SEEDS = (17, 29, 43, 71, 101)
SELECTION_PROTOCOL_SEED = 20260702
TEST_PROTOCOL_SEEDS = tuple(range(20261201, 20261221))

EPOCHS = 30
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
GRAD_CLIP_NORM = 5.0
LOSS_WEIGHTS = {"nll": 0.05, "rec": 0.25, "rel": 0.05}


def round_half_up(value: float) -> int:
    """Round to the nearest integer, with halves rounded up."""
    return int(value + 0.5) if value >= 0 else -int(-value + 0.5)


@dataclass(frozen=True)
class Condition:
    """One history-availability condition.

    family is "clean", "iid" (independent point dropout with probability rate),
    "tt" (the latest steps of a sensor share fraction are removed) or "gc" (the
    full history of a cluster of size sensors is removed). code is a stable
    integer used in random-number keys.
    """

    name: str
    family: str
    code: int
    rate: float = 0.0
    fraction: float = 0.0
    steps: int = 0
    size: int = 0


def cluster_sizes(num_nodes: int) -> tuple[int, ...]:
    """Geographic-cluster sizes for a network, scaled from the reference network."""
    return tuple(round_half_up(k * num_nodes / REFERENCE_NODES) for k in REFERENCE_CLUSTER_SIZES)


def conditions(num_nodes: int) -> list[Condition]:
    """The ten evaluation conditions in their fixed order."""
    small, medium, large = cluster_sizes(num_nodes)
    return [
        Condition("Clean", "clean", 0),
        Condition("IID-10", "iid", 1, rate=0.10),
        Condition("IID-30", "iid", 2, rate=0.30),
        Condition("IID-50", "iid", 3, rate=0.50),
        Condition("TT-25/3", "tt", 4, fraction=0.25, steps=3),
        Condition("TT-50/6", "tt", 5, fraction=0.50, steps=6),
        Condition("TT-75/12", "tt", 6, fraction=0.75, steps=12),
        Condition(f"GC-{small}", "gc", 7, size=small),
        Condition(f"GC-{medium}", "gc", 8, size=medium),
        Condition(f"GC-{large}", "gc", 9, size=large),
    ]


# Per-minibatch condition probabilities of the progressive curriculum, in the
# order of conditions(). Each stage ends at the given share of the epoch budget
# (epochs 4, 10, 18 and 30 of 30).
CURRICULUM_STAGES = (
    (4 / 30, (1.00, 0, 0, 0, 0, 0, 0, 0, 0, 0)),
    (10 / 30, (0.20, 0.40, 0.40, 0, 0, 0, 0, 0, 0, 0)),
    (18 / 30, (0, 0, 0.20, 0.20, 0.25, 0.35, 0, 0, 0, 0)),
    (30 / 30, (0, 0.10, 0.15, 0.15, 0.10, 0.15, 0.15, 0.05, 0.07, 0.08)),
)


def curriculum_probabilities(epoch: int, total_epochs: int = EPOCHS) -> tuple[float, ...]:
    """Condition probabilities for a 1-based epoch under the given epoch budget."""
    if not 1 <= epoch <= total_epochs:
        raise ValueError(f"epoch {epoch} outside 1..{total_epochs}")
    for share, probabilities in CURRICULUM_STAGES:
        if epoch <= round_half_up(share * total_epochs):
            return probabilities
    return CURRICULUM_STAGES[-1][1]
