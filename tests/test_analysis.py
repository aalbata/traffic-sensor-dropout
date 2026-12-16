"""Checks of the t distribution, the crossed seed-by-draw comparison, its simulation and the Holm adjustment."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sensordrop import simulation  # noqa: E402
from sensordrop.analysis import crossed_comparison, holm, t_critical, t_two_sided_p  # noqa: E402


def test_t_distribution_against_closed_forms():
    assert math.isclose(t_two_sided_p(2.0, 2), 1 - 2 / math.sqrt(6), rel_tol=1e-12)
    assert math.isclose(t_two_sided_p(1.5, 1), 1 - 2 / math.pi * math.atan(1.5), rel_tol=1e-12)
    assert math.isclose(t_two_sided_p(1.959963984540054, 1e7), 0.05, rel_tol=1e-5)
    r = 1 - 0.05 / 30
    assert math.isclose(t_critical(0.05 / 30, 2), r * math.sqrt(2 / (1 - r * r)), rel_tol=1e-9)
    assert round(t_critical(0.05 / 30, 2), 1) == 24.5


def test_holm():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert np.allclose(holm([0.5, 0.9]), [1.0, 1.0])


def test_single_draw_is_the_paired_t_test():
    d = np.array([[0.05], [0.07], [0.02]])
    c = crossed_comparison(d)
    sd = d[:, 0].std(ddof=1)
    assert c.df == 2 and c.source == "seeds"
    assert math.isclose(c.t, d.mean() / (sd / math.sqrt(3)), rel_tol=1e-12)


def test_degrees_of_freedom_are_seeds_minus_one_on_every_path():
    rng = np.random.default_rng(3)
    cases = {"crossed": (0.05, 0.05, 0.001), "seeds": (0.05, 0.0, 0.01), "draws": (0.0, 0.05, 0.01)}
    for source, (sa, sb, se) in cases.items():
        d = rng.normal(0, sa, (3, 1)) + rng.normal(0, sb, (1, 10)) + rng.normal(0, se, (3, 10))
        c = crossed_comparison(d)
        assert c.source == source and c.df == 2, (source, c.source, c.df)


def test_crossed_variance_coverage_and_false_positives():
    rng = np.random.default_rng(5)
    s, k, n = 3, 10, 20000
    for sa, sb, se, max_holm_rate in ((0.02, 0.01, 0.006, 0.0005), (0.02, 0.0, 0.002, 0.0025)):
        truth = sa ** 2 / s + sb ** 2 / k + se ** 2 / (s * k)
        variances, covered, holm_rejections = [], 0, 0
        for _ in range(n):
            d = 0.03 + rng.normal(0, sa, (s, 1)) + rng.normal(0, sb, (1, k)) + rng.normal(0, se, (s, k))
            c = crossed_comparison(d)
            variances.append(c.variance)
            covered += c.low <= 0.03 <= c.high
            holm_rejections += t_two_sided_p(abs(c.mean - 0.03) / math.sqrt(c.variance), c.df) < 0.05 / 30
        ratio = float(np.mean(variances)) / truth
        assert 0.98 < ratio < 1.15, ratio
        assert 0.945 < covered / n < 0.995, covered / n
        assert holm_rejections / n < max_holm_rate, holm_rejections / n



def test_simulation_statistics_match_the_comparison():
    rng = np.random.default_rng(3)
    d = rng.normal(0, 0.02, (200, 3, 1)) + rng.normal(0, 0.01, (200, 1, 5)) + rng.normal(0, 0.006, (200, 3, 5))
    grand, v, dfs, _ = simulation.statistics(d)
    for i in range(len(d)):
        c = crossed_comparison(d[i])
        assert math.isclose(c.mean, grand[i], rel_tol=1e-12, abs_tol=1e-15)
        assert math.isclose(c.variance, v[i], rel_tol=1e-9)
        assert c.df == dfs["seeds"][i]


if __name__ == "__main__":
    for fn_name, fn in list(globals().items()):
        if fn_name.startswith("test_") and callable(fn):
            fn()
            print(f"passed {fn_name}")
