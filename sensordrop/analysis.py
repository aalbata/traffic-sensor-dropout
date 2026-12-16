"""Paired comparisons over training seeds and mask draws, with Holm correction.

For one condition and one pair of models, d[s, k] is the baseline's MAE minus
the reference model's MAE for training seed s and mask draw k (both models
scored on the same draw). The draws are modeled as crossed with the seeds:
d[s, k] = mu + a[s] + b[k] + e[s, k], with independent random seed effects a,
draw effects b and residuals e. The mean difference has variance
Var(a)/S + Var(b)/K + Var(e)/(S K), estimated by
V = max(MS_A + MS_B - MS_E, MS_A, MS_B) / (S K) from the mean squares of the
two-way analysis of variance without replication. The degrees of freedom are
S - 1 in every case: the seed effects are estimated from S values, and with
S = 3 any larger value (Satterthwaite's, or K - 1 when V uses MS_B alone)
rejects a true null more often than the nominal rate at the small significance
levels of a Holm correction when seed variation dominates. With a single draw
(clean history) the test is the paired t-test over seeds. The t distribution is
evaluated through the regularized incomplete beta function, so no statistics
library is needed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np


def _beta_continued_fraction(a: float, b: float, x: float) -> float:
    """Continued fraction of the incomplete beta function (modified Lentz method)."""
    tiny, eps = 1e-300, 1e-15
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 10000):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            return h
    raise RuntimeError("incomplete beta continued fraction did not converge")


def betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b)."""
    if not 0.0 <= x <= 1.0:
        raise ValueError("x must lie in [0, 1]")
    if x in (0.0, 1.0):
        return x
    log_front = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(log_front) * _beta_continued_fraction(a, b, x) / a
    return 1.0 - math.exp(log_front) * _beta_continued_fraction(b, a, 1.0 - x) / b


def t_two_sided_p(t: float, df: float) -> float:
    """Two-sided p-value of a t statistic with (possibly fractional) degrees of freedom."""
    if math.isinf(t):
        return 0.0
    return betainc(df / 2.0, 0.5, df / (df + t * t))


@lru_cache(maxsize=None)
def t_critical(alpha: float, df: float) -> float:
    """c with two-sided p-value alpha: P(|T| > c) = alpha."""
    lo, hi = 0.0, 1.0
    while t_two_sided_p(hi, df) > alpha:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if t_two_sided_p(mid, df) > alpha:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@dataclass
class Comparison:
    mean: float
    variance: float
    df: float
    t: float
    p: float
    low: float
    high: float
    source: str
    seed_component: float | None
    draw_component: float | None
    residual_component: float | None


def crossed_comparison(d: np.ndarray, level: float = 0.95) -> Comparison:
    """Mean of d (seeds x draws) with its interval and two-sided t-test under the crossed design."""
    d = np.asarray(d, dtype=np.float64)
    if d.ndim != 2 or d.shape[0] < 2:
        raise ValueError("d must have shape (seeds, draws) with at least two seeds")
    s, k = d.shape
    mean = float(d.mean())
    if k == 1:
        ms_a = float(d[:, 0].var(ddof=1))
        variance, df, source = ms_a / s, float(s - 1), "seeds"
        components = (ms_a, None, None)
    else:
        rows, cols = d.mean(axis=1), d.mean(axis=0)
        ms_a = k * float(((rows - mean) ** 2).sum()) / (s - 1)
        ms_b = s * float(((cols - mean) ** 2).sum()) / (k - 1)
        residual = d - rows[:, None] - cols[None, :] + mean
        ms_e = float((residual ** 2).sum()) / ((s - 1) * (k - 1))
        combined = ms_a + ms_b - ms_e
        df = float(s - 1)
        if combined >= max(ms_a, ms_b):
            variance, source = combined / (s * k), "crossed"
        elif ms_a >= ms_b:
            variance, source = ms_a / (s * k), "seeds"
        else:
            variance, source = ms_b / (s * k), "draws"
        components = (max(0.0, (ms_a - ms_e) / k), max(0.0, (ms_b - ms_e) / s), ms_e)
    if variance > 0:
        t = mean / math.sqrt(variance)
        half = t_critical(1.0 - level, df) * math.sqrt(variance)
    else:
        t = math.copysign(math.inf, mean) if mean != 0 else 0.0
        half = 0.0
    p = t_two_sided_p(abs(t), df) if t != 0 else 1.0
    return Comparison(mean, variance, df, t, p, mean - half, mean + half, source, *components)


def holm(p_values) -> np.ndarray:
    """Holm-adjusted p-values in the original order."""
    p = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(p, kind="stable")
    m = len(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[index]))
        adjusted[index] = running
    return adjusted
