"""Checks of the causal fill, the ablation switches, the persistent-outage generator and the shared scorer."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sensordrop import config, data, features, graphs, masks, outages  # noqa: E402
from sensordrop.evaluate import ErrorSums, destandardize, evaluate, evaluate_many, sensor_groups, window_removals  # noqa: E402
from sensordrop.losses import training_loss  # noqa: E402
from sensordrop.models import build_model, causal_fill  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DATA_DIR = Path(__file__).resolve().parents[1] / "data"


class Skipped(Exception):
    """Raised by a check whose inputs are absent; the runner reports it as skipped."""


def small_network(steps=3000, nodes=40):
    prepared = data.prepare(data.synthetic_series(steps=steps, nodes=nodes))
    series = prepared.series
    dist = graphs.haversine_km(series.latitude, series.longitude)
    order = graphs.neighbor_order(dist)
    return (prepared, graphs.physical_support(dist, config.PHYSICAL_NEIGHBORS), graphs.synthetic_road_adjacency(dist),
            order, masks.RemovalGenerator(nodes, order))


def test_week_slots_and_profile():
    stamps = np.array(["2017-01-02T00:00", "2017-01-02T00:05", "2017-01-08T23:55"], dtype="datetime64[m]")
    assert data.week_slots(stamps).tolist() == [0, 1, data.SLOTS_PER_WEEK - 1]  # 2017-01-02 was a Monday
    series = data.synthetic_series(steps=4032, nodes=3)
    slots = data.week_slots(series.timestamps)
    series.native[:, 1] &= slots != 5          # weekly slot 5 never observed for sensor 1
    series.native[:, 2] &= slots % data.SLOTS_PER_DAY != 7  # slot 7 of every day never observed for sensor 2
    profile = data.slot_profile(series, slots, 2016)
    rows = np.flatnonzero((slots[:2016] == 300) & series.native[:2016, 0])
    assert np.isclose(profile[300, 0], series.speed[rows, 0].astype(np.float64).mean())
    day = np.flatnonzero((slots[:2016] % data.SLOTS_PER_DAY == 5) & series.native[:2016, 1])
    assert np.isclose(profile[5, 1], series.speed[day, 1].astype(np.float64).mean())
    observed = series.native[:2016, 2]
    assert np.isclose(profile[7, 2], series.speed[:2016, 2][observed].astype(np.float64).mean())


def test_causal_fill_rule():
    value = torch.tensor([[1.0, 0.0, 0.0, 4.0], [0.0, 0.0, 3.0, 0.0]]).T  # (P=4, N=2)
    avail = torch.tensor([[1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.0]]).T
    x = torch.zeros(1, 4, 2, 7)
    x[0, :, :, 0], x[0, :, :, 1] = value, avail
    x[0, :, :, 2] = 0.5
    fallback = torch.full((1, 4, 2), -9.0)
    fallback[0, 1, 1] = -7.0
    filled = causal_fill(x, fallback)
    assert filled[0, :, 0, 0].tolist() == [1.0, 1.0, 1.0, 4.0]
    assert filled[0, :, 1, 0].tolist() == [-9.0, -7.0, 3.0, 3.0]
    assert torch.equal(filled[..., 1:], x[..., 1:])


def test_fill_pipeline_and_ablation_switches():
    prepared, physical, road, _, gen = small_network()
    origins = prepared.windows("train")[:8]
    cond = config.conditions(40)[6]
    removal, _ = gen.batch(cond, [masks.window_key(masks.DOMAIN_TRAIN, 17, cond, int(t), epoch=1) for t in origins])
    batch = features.build_batch(prepared, origins, removal).to(DEVICE)
    torch.manual_seed(0)
    fill = build_model("fill-gwn", 40, physical, road).to(DEVICE)
    out = fill(batch.x, batch.future_calendar, fallback=batch.fallback)
    assert out["prediction"].shape == (8, 12, 40)
    try:
        fill(batch.x, batch.future_calendar)
        raise AssertionError("the fill pipeline ran without fallback values")
    except ValueError:
        pass
    torch.manual_seed(0)
    blind = build_model("far-gf-rc", 40, physical, road, failure_inputs=False).to(DEVICE).eval()
    altered = batch.x.clone()
    altered[..., 1] = 0.0
    altered[..., 2] = 0.7
    with torch.no_grad():
        a = blind(batch.x, batch.future_calendar)["prediction"]
        b = blind(altered, batch.future_calendar)["prediction"]
    assert torch.equal(a, b), "failure_inputs=False still reads the availability or gap channel"
    torch.manual_seed(0)
    full = build_model("far-gf-rc", 40, physical, road).to(DEVICE)
    outputs = full(batch.x, batch.future_calendar)
    total, terms = training_loss(outputs, batch)
    assert set(terms) == {"forecast", "nll", "rec", "rel"}
    reduced, terms = training_loss(outputs, batch, {**config.LOSS_WEIGHTS, "rec": 0.0, "nll": 0.0})
    assert set(terms) == {"forecast", "rel"}
    assert torch.isclose(reduced, terms["forecast"] + config.LOSS_WEIGHTS["rel"] * terms["rel"])
    for options in ({"use_physical": False}, {"use_adaptive": False}, {"reliability_mode": "none"},
                    {"reliability_mode": "mask"}):
        model = build_model("far-gf-rc", 40, physical, road, **options).to(DEVICE)
        loss, _ = training_loss(model(batch.x, batch.future_calendar), batch)
        loss.backward()
        assert torch.isfinite(loss), options


def test_outage_generator_share_durations_and_gap():
    pool = np.array([3, 3, 5, 8, 12, 40, 200])
    gen = outages.OutageGenerator(pool, 0.05, 30)
    for level in outages.LEVELS:
        out = gen.series(level, 20261201, 60000)
        assert np.array_equal(out, gen.series(level, 20261201, 60000)), "draw is not deterministic"
        share = gen.share(level)
        assert abs(out.mean() - share) < 0.15 * share, (level.name, out.mean(), share)
        assert abs(out[:500].mean() - share) < 0.6 * share + 0.02, "start is far from the stationary share"
        inner = []
        for j in range(out.shape[1]):
            change = np.diff(np.concatenate(([0], out[:, j].astype(np.int8), [0])))
            s, e = np.flatnonzero(change == 1), np.flatnonzero(change == -1)
            keep = (s > 0) & (e < out.shape[0])
            inner.extend((e - s)[keep].tolist())
        # Adjacent outages separated by no operating step cannot occur, so every complete run is a pooled duration.
        assert set(inner) <= set(pool.tolist()), sorted(set(inner) - set(pool.tolist()))[:5]
    assert not np.array_equal(gen.series(outages.LEVELS[2], 20261201, 2000), gen.series(outages.LEVELS[2], 20261202, 2000))

    prepared = data.prepare(data.synthetic_series(steps=6000, nodes=30))
    origins = prepared.windows("test")
    gen = outages.OutageGenerator(pool, 0.05, 30)
    draw = outages.draw_for_windows(gen, outages.LEVELS[2], 20261203, prepared.native, prepared.gap, origins)
    effective = prepared.native & True
    effective[draw.start:draw.start + len(draw.out)] &= ~draw.out
    full_gap = data.native_gap(effective)
    rows = origins - 13
    assert np.array_equal(draw.gap_before[rows], full_gap[rows]), "elapsed gap before the windows is not exact"
    batch = features.build_batch(prepared, origins[:50], draw.removal(origins[:50]), gap_before=draw.gap_before)
    hist = origins[:50, None] + np.arange(-12, 0)[None, :]
    assert np.array_equal(batch.x[..., 1].numpy() > 0.5, effective[hist])
    expected_gap = np.minimum(full_gap[hist], config.GAP_CAP_STEPS) / config.GAP_CAP_STEPS
    assert np.allclose(batch.x[..., 2].numpy(), expected_gap), "gap channel differs from the gap of the outage series"


def test_natural_durations_of_metr_la():
    if not (DATA_DIR / "metr-la.h5").exists():
        raise Skipped("METR-LA file not found")
    series = data.load_dataset("metr-la", DATA_DIR)
    pool, share = outages.natural_durations(series, data.partition_bounds(series.steps)["train"][1])
    assert pool.size == 2501 and pool.max() == 1145 and np.median(pool) == 8, (pool.size, pool.max(), np.median(pool))
    assert round(float(pool.mean()), 2) == 32.86 and round(share, 4) == 0.0175, (pool.mean(), share)


@torch.inference_mode()
def reference_evaluate(model, prepared, origins, condition, generator, keys, near, batch_size=64, device="cpu"):
    """The scorer used before the shared scorer: NumPy sums on the CPU, one model at a time."""
    model.eval()
    sums = ErrorSums.zeros(config.HORIZON_STEPS, prepared.num_nodes)
    for start in range(0, len(origins), batch_size):
        chunk = origins[start:start + batch_size]
        removal, affected = generator.batch(condition, keys[start:start + batch_size])
        batch = features.build_batch(prepared, chunk, removal).to(device)
        forecast = destandardize(model(batch.x, batch.future_calendar)["prediction"], prepared).double().cpu().numpy()
        target = batch.target_raw.double().cpu().numpy()
        valid = batch.target_valid.cpu().numpy()
        error = np.where(valid, forecast - target, 0.0)
        abs_error = np.abs(error)
        sums.abs_error += abs_error.sum(axis=0)
        sums.sq_error += (error ** 2).sum(axis=0)
        sums.ape += np.where(valid, abs_error / np.where(valid, target, 1.0), 0.0).sum(axis=0)
        sums.target += np.where(valid, target, 0.0).sum(axis=0)
        sums.count += valid.sum(axis=0)
        if condition.family in ("gc", "tt"):
            groups = sensor_groups(condition, affected, near)
            for g in range(3):
                member = (groups == g)[:, None, :] & valid
                sums.group_abs[g] += np.where(member, abs_error, 0.0).sum(axis=(0, 2))
                sums.group_count[g] += member.sum(axis=(0, 2))
                sums.group_sq[g] += np.where(member, error ** 2, 0.0).sum(axis=(0, 2))
    return sums


def test_shared_scorer_matches_reference():
    prepared, physical, road, order, gen = small_network(steps=4000, nodes=40)
    near = order[:, 1:config.PHYSICAL_NEIGHBORS + 1]
    origins = prepared.windows("test")[:300]
    torch.manual_seed(1)
    models = [build_model(name, 40, physical, road, seed=17).to(DEVICE) for name in ("far-gf-rc", "graph-wavenet")]
    worst = 0.0
    for cond in config.conditions(40):
        keys = [masks.window_key(masks.DOMAIN_TEST, 20261201, cond, int(t)) for t in origins]
        reference = [reference_evaluate(m, prepared, origins, cond, gen, keys, near, device=DEVICE) for m in models]
        single = [evaluate(m, prepared, origins, cond, gen, keys, near, device=DEVICE) for m in models]
        rule = "affected" if cond.family in ("gc", "tt") else ("availability" if cond.family == "clean" else "none")
        shared = evaluate_many(models, prepared, origins, window_removals(cond, gen, keys), rule, cond, near,
                               device=DEVICE)
        for ref, one, many in zip(reference, single, shared):
            for field in ("abs_error", "sq_error", "ape", "target", "count"):
                for new in (one, many):
                    a, b = getattr(ref, field), getattr(new, field)
                    assert np.allclose(a, b, rtol=1e-12, atol=1e-9), (cond.name, field)
                    worst = max(worst, float(np.max(np.abs(a - b) / np.maximum(np.abs(a), 1e-300))))
            assert np.array_equal(one.abs_error, many.abs_error) and np.array_equal(one.count, many.count)
            if cond.family in ("gc", "tt"):
                assert np.allclose(ref.group_abs, many.group_abs, rtol=1e-12) and np.array_equal(ref.group_count, many.group_count)
                assert np.allclose(ref.group_sq, many.group_sq, rtol=1e-12)
                assert np.array_equal(one.group_sq, many.group_sq)
                assert np.allclose(many.group_sq.sum(axis=0), many.sq_error.sum(axis=1), rtol=1e-12)
            if cond.family == "clean":
                assert np.isclose(many.group_count.sum(), many.count.sum())
                assert np.isclose(many.group_sq.sum(), many.sq_error.sum())
    print(f"largest relative difference from the reference scorer: {worst:.2e}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default=DEVICE, help="device for the model checks: cuda for the first GPU or cpu "
                        "(default: cuda when a GPU is available)")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="folder with the benchmark files")
    arguments = parser.parse_args()
    DEVICE, DATA_DIR = arguments.device, arguments.data_dir
    for fn_name, fn in list(globals().items()):
        if fn_name.startswith("test_") and callable(fn):
            try:
                fn()
            except Skipped as reason:
                print(f"skipped {fn_name}: {reason}")
            else:
                print(f"passed {fn_name}")
