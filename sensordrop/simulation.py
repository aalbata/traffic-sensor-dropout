"""False-positive rate, interval coverage and power of the crossed seed-by-draw comparison.

Simulates paired differences d[s, k] = delta + a[s] + b[k] + e[s, k] for S = 3 training
seeds and K mask draws (K = 5, the number of draws in the study, and K = 10), with normal
seed, draw and residual effects whose standard deviations (mph) follow five patterns.
The variance of the mean is estimated as V = max(MS_A + MS_B - MS_E, MS_A, MS_B) / (S K),
as in sensordrop.analysis, and combined with three rules for the degrees of freedom:
  satterthwaite   Satterthwaite's value for the combined term, S - 1 for MS_A alone,
                  K - 1 for MS_B alone;
  seeds-or-draws  S - 1 whenever MS_A enters V, K - 1 when V is MS_B alone;
  seeds           S - 1 in every case, the rule of sensordrop.analysis.
With delta = 0 the module records how often the two-sided test rejects at 0.05 and at
0.05/30 (the first step of the Holm correction over 30 comparisons); 1 minus the first
rate is the coverage of the 95% interval. With delta > 0 it records the power at 0.05/30,
with delta given in multiples of the true standard deviation of the mean. The
implementation in sensordrop.analysis is checked against the seeds rule on 300 replicates
of every pattern. The computation uses NumPy only and takes about a minute on one CPU core.

Usage: python -m sensordrop.simulation --out results/simulation.txt
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .analysis import betainc, crossed_comparison, t_critical

S, N, ALPHA, HOLM_FIRST = 3, 100_000, 0.05, 0.05 / 30
PATTERNS = (("seed-dominant", 0.02, 0.01, 0.006), ("balanced", 0.01, 0.01, 0.006),
            ("draw-dominant", 0.003, 0.02, 0.006), ("residual-dominant", 0.002, 0.002, 0.02),
            ("seed-only", 0.02, 0.0, 0.002))
DRAWS = (10, 5)
EFFECTS = (5, 10, 20, 40)
SEED = 11
p_value = np.frompyfunc(lambda t, df: betainc(df / 2.0, 0.5, df / (df + t * t)), 2, 1)


def statistics(d: np.ndarray):
    """Mean, V, the degrees of freedom of the three rules and the share of V = MS_B alone, for d of shape (N, S, K)."""
    n, s, k = d.shape
    grand = d.mean(axis=(1, 2))
    rows, cols = d.mean(axis=2), d.mean(axis=1)
    ms_a = k * ((rows - grand[:, None]) ** 2).sum(axis=1) / (s - 1)
    ms_b = s * ((cols - grand[:, None]) ** 2).sum(axis=1) / (k - 1)
    resid = d - rows[:, :, None] - cols[:, None, :] + grand[:, None, None]
    ms_e = (resid ** 2).sum(axis=(1, 2)) / ((s - 1) * (k - 1))
    combined = ms_a + ms_b - ms_e
    crossed = combined >= np.maximum(ms_a, ms_b)
    seeds = ~crossed & (ms_a >= ms_b)
    draws = ~crossed & ~seeds
    v = np.where(crossed, combined, np.where(seeds, ms_a, ms_b)) / (s * k)
    satt = combined ** 2 / (ms_a ** 2 / (s - 1) + ms_b ** 2 / (k - 1) + ms_e ** 2 / ((s - 1) * (k - 1)))
    df = {"satterthwaite": np.where(crossed, satt, np.where(seeds, s - 1.0, k - 1.0)),
          "seeds-or-draws": np.where(draws, k - 1.0, s - 1.0),
          "seeds": np.full(n, s - 1.0)}
    return grand, v, df, draws.mean()


def report() -> list[str]:
    """The lines of the report; every K and pattern draws its effects from one generator in a fixed order."""
    rng = np.random.default_rng(SEED)
    lines = [f"S = {S} seeds, {N} simulated comparisons per pattern; nominal rates {ALPHA} and {HOLM_FIRST:.5f}",
             "power: rejection rate at 0.05/30 when the true mean difference is c times the true "
             "standard deviation of the mean"]
    for k in DRAWS:
        lines.append(f"\nK = {k} draws")
        lines.append(f"{'pattern':18s} {'sd seed/draw/resid':20s} {'MS_B alone':>10s} {'rule':15s} "
                     f"{'reject .05':>10s} {'coverage':>9s} {'reject .05/30':>13s} "
                     + " ".join(f"{'power c=' + str(c):>11s}" for c in EFFECTS))
        for name, sa, sb, se in PATTERNS:
            d = (rng.normal(0, sa, (N, S, 1)) + rng.normal(0, sb, (N, 1, k))
                 + rng.normal(0, se, (N, S, k)))
            sd_mean = np.sqrt(sa ** 2 / S + sb ** 2 / k + se ** 2 / (S * k))
            grand, v, dfs, draws_share = statistics(d)
            se_hat = np.sqrt(v)
            for rule, df in dfs.items():
                p0 = p_value(np.abs(grand) / se_hat, df).astype(float)
                powers = [float((p_value(np.abs(grand + c * sd_mean) / se_hat, df).astype(float)
                                 < HOLM_FIRST).mean()) for c in EFFECTS]
                lines.append(f"{name:18s} {f'{sa}/{sb}/{se}':20s} {draws_share:10.4f} {rule:15s} "
                             f"{(p0 < ALPHA).mean():10.4f} {(p0 >= ALPHA).mean():9.4f} "
                             f"{(p0 < HOLM_FIRST).mean():13.5f} " + " ".join(f"{x:11.3f}" for x in powers))
            check = d[:300]
            p_seeds = p_value(np.abs(grand[:300]) / se_hat[:300], dfs["seeds"][:300]).astype(float)
            p_impl = np.array([crossed_comparison(x).p for x in check])
            if not np.allclose(p_impl, p_seeds, rtol=1e-9, atol=1e-12):
                raise SystemExit(f"sensordrop.analysis.crossed_comparison disagrees with the seeds rule ({name})")
    lines.append("\ncritical |t| at 0.05/30: df 2 %.2f, df 4 %.2f, df 9 %.2f"
                 % (t_critical(HOLM_FIRST, 2), t_critical(HOLM_FIRST, 4), t_critical(HOLM_FIRST, 9)))
    lines.append("sensordrop.analysis.crossed_comparison agrees with the seeds rule on every checked replicate")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, help="text file for the report; printed only if omitted")
    args = parser.parse_args()
    text = "".join(line + "\n" for line in report())
    print(text, end="")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
