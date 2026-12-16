"""Checks of sensordrop.uncertainty: rank correlation, interval coverage, bins and the agreement with saved scoring.

The last check recomputes the forecasts of one released FAR-GF-RC run (PEMS-BAY,
training seed 17) on the test windows for one mask draw of every condition and
outage level, and requires the MAE of every pass to equal the released error
sums; it is skipped when that run, the benchmark files or a GPU are absent.
"""
from __future__ import annotations

import csv
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sensordrop import uncertainty  # noqa: E402
from sensordrop.uncertainty import (GAP_EDGES, SCALE_EDGES, SCORE_EDGES, Accumulator, average_ranks,  # noqa: E402
                                    spearman)

PROJECT = Path(__file__).resolve().parents[1]
RUN = PROJECT / "runs" / "pems-bay" / "far-gf-rc" / "seed17"
DATA = PROJECT / "data"


class Skipped(Exception):
    """Raised by a check whose inputs are absent; the runner reports it as skipped."""


def reference_ranks(values: np.ndarray) -> np.ndarray:
    """Average ranks by direct counting."""
    less = (values[:, None] > values[None, :]).sum(axis=1)
    equal = (values[:, None] == values[None, :]).sum(axis=1)
    return less + (equal + 1) / 2.0


def test_ranks_and_spearman() -> None:
    rng = np.random.default_rng(3)
    a = np.round(rng.normal(size=400), 1)  # many ties
    b = a + rng.normal(scale=0.7, size=400)
    ranks = average_ranks(torch.from_numpy(a)).numpy()
    assert np.allclose(ranks, reference_ranks(a))
    ra, rb = reference_ranks(a), reference_ranks(b)
    expected = np.corrcoef(ra, rb)[0, 1]
    assert abs(spearman(torch.from_numpy(a), torch.from_numpy(b)) - expected) < 1e-12
    assert abs(spearman(torch.from_numpy(a), torch.from_numpy(-a)) + 1.0) < 1e-12


def synthetic_batch(rng: np.random.Generator, spread: float):
    """Errors drawn with standard deviation spread * sigma; history availability, gaps and scores by construction."""
    b, h, n, p = 400, 12, 30, 12
    sigma = np.exp(rng.uniform(np.log(0.3), np.log(30.0), size=(b, h, n)))
    target = 60.0 + rng.normal(size=(b, h, n))
    forecast = target + spread * sigma * rng.normal(size=(b, h, n))
    valid = rng.uniform(size=(b, h, n)) > 0.1
    available = rng.uniform(size=(b, p, n)) > 0.3
    gap = np.where(available, 0, rng.integers(1, 289, size=(b, p, n)))
    score = np.where(available, 0.99, 0.01)
    t = lambda x: torch.from_numpy(np.asarray(x))  # noqa: E731
    return t(forecast), t(sigma), t(score), t(target), t(valid), t(available), t(gap.astype(np.float64)), None


def test_coverage_bins_and_reliability_sums() -> None:
    rng = np.random.default_rng(11)
    spread = 1.5
    acc = Accumulator("cpu", factor=spread)
    forecast, sigma, score, target, valid, available, gap, groups = synthetic_batch(rng, spread)
    acc.add(forecast, sigma, score, target, valid, available, gap, groups)
    t = acc.totals()
    n = int(valid.sum())
    assert t["cells"] == n
    assert abs(t["rms_z"] - spread) < 0.02
    assert abs(t["rms_z_rescaled"] - 1.0) < 0.02
    for level, q in zip(uncertainty.LEVELS, uncertainty.QUANTILES):
        expected_raw = math.erf(q / spread / math.sqrt(2.0))
        assert abs(t[f"cover{int(100 * level)}"] - expected_raw) < 0.01
        assert abs(t[f"cover{int(100 * level)}_rescaled"] - level) < 0.01
    error = (forecast - target)[valid]
    assert abs(t["mae"] - float(error.abs().mean())) < 1e-12
    assert abs(t["rmse"] - float(error.square().mean().sqrt())) < 1e-12
    # Bins partition the valid cells by sigma.
    assert int(acc.bins[0].sum()) == n
    s = sigma[valid].numpy()
    edges = list(SCALE_EDGES) + [math.inf]
    counts = [int(((s >= lo) & (s < hi)).sum()) for lo, hi in zip(edges[:-1], edges[1:])]
    assert [int(c) for c in acc.bins[0]] == counts
    # History cells: available cells in column 0, unavailable cells by elapsed gap.
    av = available.numpy()
    g = gap.numpy()
    assert int(acc.history[0, 0]) == int(av.sum())
    for j in range(1, len(GAP_EDGES)):
        lo, hi = GAP_EDGES[j - 1], GAP_EDGES[j]
        assert int(acc.history[0, j]) == int(((~av) & (g >= lo) & (g < hi)).sum())
    assert abs(float(acc.history[1, 0]) / float(acc.history[0, 0]) - 0.99) < 1e-9
    # Latest-step categories: availability crossed with the score bins.
    latest_available = av[:, -1, :]
    assert int(acc.latest[0, 1, len(SCORE_EDGES) - 2]) == int((latest_available & valid.numpy().any(axis=1)).sum())
    assert int(acc.latest[0, 0, 0]) == int((~latest_available & valid.numpy().any(axis=1)).sum())
    assert int(acc.latest[1].sum()) == n


def test_trace_sensor_rule() -> None:
    class Draw:
        start = 100
        out = np.zeros((2000, 4), dtype=bool)

    draw = Draw()
    origins = np.arange(400, 1400)
    draw.out[400 - 100:430 - 100, 0] = True    # touches the first origin: not chosen
    draw.out[600 - 100:620 - 100, 1] = True    # too short
    draw.out[700 - 100:760 - 100, 2] = True    # chosen
    draw.out[800 - 100:900 - 100, 3] = True
    assert uncertainty.trace_sensor(draw, origins, windows=576, min_episode=36) == (2, 700, 760)


def test_agreement_with_saved_scoring() -> None:
    needed = (RUN / "best.pt", DATA / "pems-bay.h5", DATA / "metr-la.h5")
    if not all(p.exists() for p in needed) or not torch.cuda.is_available():
        raise Skipped("released run, benchmark files or GPU absent")
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "uncertainty"
        uncertainty.main(["--data-dir", str(DATA), "--runs", str(RUN), "--out", str(out), "--draws", "1",
                          "--outage-draws", "1", "--partition", "test", "--device", "cuda"])
        status = json.loads((out / "status.json").read_text())
        assert status["largest_relative_mae_difference"] < 1e-9, status
        rows = list(csv.DictReader(open(out / "passes.csv", encoding="utf-8")))
        assert len(rows) == 1 + 9 + 3
        assert all(float(r["mae_relative_difference"]) < 1e-9 for r in rows)
        assert all(-1.0 <= float(r["spearman"]) <= 1.0 for r in rows)
        trace = json.loads((out / "trace.json").read_text())
        with np.load(out / "trace.npz") as arrays:
            assert arrays["forecast"].shape == (576, 3) and arrays["score"].shape == (576,)
        assert trace["episode_end_row"] - trace["episode_first_row"] >= 36
        history = list(csv.DictReader(open(out / "history_reliability.csv", encoding="utf-8")))
        assert {r["kind"] for r in history} == {"available", "unavailable"}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DATA, help="folder with the benchmark files")
    parser.add_argument("--run", type=Path, default=RUN, help="released FAR-GF-RC run folder for the agreement check")
    arguments = parser.parse_args()
    DATA, RUN = arguments.data_dir, arguments.run
    for name, function in list(globals().items()):
        if name.startswith("test_") and callable(function):
            try:
                function()
            except Skipped as reason:
                print(f"{name}: skipped ({reason})")
            else:
                print(f"{name}: passed")
