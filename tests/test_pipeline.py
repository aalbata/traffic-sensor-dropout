"""Checks of partitions, masks, input features, model shapes and the training objective."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sensordrop import config, data, features, graphs, masks  # noqa: E402
from sensordrop.losses import training_loss  # noqa: E402
from sensordrop.models import build_model, count_parameters  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def prepared_synthetic(steps=52116, nodes=325):
    series = data.synthetic_series(steps=steps, nodes=nodes)
    return data.prepare(series)


def test_partitions_match_published_counts():
    bounds = data.partition_bounds(52116)
    assert bounds == {"train": (0, 36481), "selection": (36481, 39087), "calibration": (39087, 41692),
                      "test": (41692, 52116)}
    counts = [len(data.window_starts(bounds[k])) for k in ("train", "selection", "calibration", "test")]
    assert counts == [36458, 2595, 2594, 10413], counts


def test_condition_sizes():
    assert config.cluster_sizes(325) == (8, 16, 32)
    assert config.cluster_sizes(207) == (5, 10, 20)
    assert [config.round_half_up(f * 325) for f in (0.25, 0.5, 0.75)] == [81, 163, 244]


def test_curriculum_rows_sum_to_one():
    for epoch in range(1, 31):
        assert abs(sum(config.curriculum_probabilities(epoch)) - 1.0) < 1e-12
    assert config.curriculum_probabilities(4)[0] == 1.0
    assert config.curriculum_probabilities(5)[1] == 0.40
    assert config.curriculum_probabilities(18)[5] == 0.35
    assert config.curriculum_probabilities(19)[9] == 0.08


def test_selection_assignment_counts():
    counts = np.bincount(masks.selection_assignment(2595), minlength=9)
    assert sorted(counts.tolist()) == [288] * 6 + [289] * 3


def test_masks_are_deterministic_and_contained():
    prepared = prepared_synthetic()
    dist = graphs.haversine_km(prepared.series.latitude, prepared.series.longitude)
    generator = masks.RemovalGenerator(325, graphs.neighbor_order(dist))
    conds = config.conditions(325)
    origins = prepared.windows("test")[:64]
    for cond in conds:
        keys = [masks.window_key(masks.DOMAIN_TEST, 20261201, cond, int(t)) for t in origins]
        r1, a1 = generator.batch(cond, keys)
        r2, a2 = generator.batch(cond, keys)
        assert np.array_equal(r1, r2) and np.array_equal(a1, a2)
        batch = features.build_batch(prepared, origins, r1)
        removed = batch.removed.numpy()
        native_hist = prepared.native[origins[:, None] + np.arange(-12, 0)[None, :]]
        assert not np.any(removed & ~native_hist)
        if cond.family == "tt":
            assert np.all(a1.sum(axis=1) == config.round_half_up(cond.fraction * 325))
            assert not r1[:, : 12 - cond.steps].any()
        if cond.family == "gc":
            assert np.all(a1.sum(axis=1) == cond.size)


def test_gap_channel_counts_consecutive_unavailable_steps():
    prepared = prepared_synthetic(steps=2000, nodes=20)
    origins = np.array([500])
    removal = np.zeros((1, 12, 20), dtype=bool)
    removal[0, 8:, 3] = True
    batch = features.build_batch(prepared, origins, removal)
    gap = batch.x[0, :, 3, 2].numpy() * config.GAP_CAP_STEPS
    expected = np.array([0] * 8 + [1, 2, 3, 4], dtype=np.float32)
    if prepared.native[origins[0] - 12: origins[0], 3].all():
        assert np.allclose(gap, expected), gap


def test_models_forward_and_backward():
    prepared = prepared_synthetic(steps=3000, nodes=40)
    series = prepared.series
    dist = graphs.haversine_km(series.latitude, series.longitude)
    physical = graphs.physical_support(dist, config.PHYSICAL_NEIGHBORS)
    road = graphs.synthetic_road_adjacency(dist)
    origins = prepared.windows("train")[:8]
    cond = config.conditions(40)[5]
    gen = masks.RemovalGenerator(40, graphs.neighbor_order(dist))
    removal, _ = gen.batch(cond, [masks.window_key(masks.DOMAIN_TRAIN, 17, cond, int(t), epoch=1) for t in origins])
    batch = features.build_batch(prepared, origins, removal).to(DEVICE)
    for name in ("far-gf-rc", "ms-gru", "graph-wavenet", "dcrnn"):
        torch.manual_seed(0)
        model = build_model(name, 40, physical, road, seed=17).to(DEVICE)
        out = model(batch.x, batch.future_calendar, target=batch.target, step=10)
        assert out["prediction"].shape == (8, 12, 40), (name, out["prediction"].shape)
        loss, _ = training_loss(out, batch)
        loss.backward()
        assert torch.isfinite(loss)
        assert count_parameters(model) > 0


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default=DEVICE, help="device for the model checks: cuda for the first GPU or cpu "
                        "(default: cuda when a GPU is available)")
    DEVICE = parser.parse_args().device
    for fn_name, fn in list(globals().items()):
        if fn_name.startswith("test_") and callable(fn):
            fn()
            print(f"passed {fn_name}")
