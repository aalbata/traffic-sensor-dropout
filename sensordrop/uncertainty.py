"""Predicted scale and reliability scores of FAR-GF-RC checkpoints against forecast errors.

The forecasts of FAR-GF-RC checkpoints are recomputed on the passes of the
main scoring, with the same masks and batches, together with the predicted log
scale and the reliability scores, and the MAE of every pass is checked against
the saved error sums. The predicted scale in mph is
sigma = exp(log scale) * (training standard deviation of the sensor + 1e-6),
the standard deviation of the Gaussian predictive distribution of the training
objective. One factor per checkpoint, the maximum-likelihood multiplier of
sigma on the calibration windows (every condition once, equal weight), gives
the rescaled scale.

Sums over natively valid target cells, per checkpoint, pass and draw:
  errors        count, absolute and squared error
  scale         sigma, squared sigma, squared standardized error e / sigma, and
                targets inside the central 50, 80, 90 and 95% Gaussian
                intervals, for sigma and for the rescaled sigma
  ranking       Spearman rank correlation between sigma and the absolute error
  leads, groups the same per forecast lead and per sensor group of the main scoring
  scale bins    cells grouped by sigma (edges in mph)
  reliability   history cells: score of available cells and of unavailable
                cells by elapsed gap; forecast cells grouped by the availability
                and the score of the sensor's latest history value
A trace of one sensor under a persistent outage, chosen by a fixed rule, is
saved for the figure.

Files written to --out: factors.csv, passes.csv, leads.csv, groups.csv,
scale_bins.csv, history_reliability.csv, latest_reliability.csv, summary.csv,
trace.npz, trace.json and status.json. The test windows are used only when no
run queue is active in the runs folder.

Usage: python -m sensordrop.uncertainty --data-dir <data> --runs <run dirs> --out <folder>
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from . import config, masks, outages
from .evaluate import ErrorSums, availability_groups, destandardize, group_rule, sensor_groups, window_removals
from .features import build_batch
from .results import GROUP_NAMES, slug
from .score import Entry, ScorePass, load_model, outage_passes, standard_passes
from .train import Context

LEVELS = (0.50, 0.80, 0.90, 0.95)
# Standard normal quantiles at (1 + level) / 2: half-widths of the central intervals in units of sigma.
QUANTILES = (0.6744897501960817, 1.2815515655446004, 1.6448536269514722, 1.959963984540054)
COVER90 = LEVELS.index(0.90)
# Edges of the sigma bins in mph; the last bin is open.
SCALE_EDGES = (0.0, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0)
# Elapsed-gap bins of unavailable history cells, in steps: [1, 2), [2, 4), ..., [97, 289).
GAP_EDGES = (1, 2, 4, 7, 13, 25, 49, 97, 289)
# Bins of the latest-step reliability score: [0, 0.05), [0.05, 0.5), [0.5, 0.95), [0.95, 1].
SCORE_EDGES = (0.0, 0.05, 0.5, 0.95, 1.0)
BATCH_SIZE = 64
FACTOR_SEED = config.TEST_PROTOCOL_SEEDS[0]
TRACE_TRAINING_SEED = 17
TRACE_LEVEL = "Persistent-30"
TRACE_DRAW = config.TEST_PROTOCOL_SEEDS[0]
TRACE_WINDOWS = 576
TRACE_MIN_EPISODE = 36
TRACE_LEADS = (1, 3, 12)

LEAD_FIELDS = ("cells", "abs", "sq", "sigma", "sigma_sq", "z_sq", "inside90", "inside90_rescaled")
BIN_FIELDS = ("cells", "abs", "sq", "sigma", "sigma_sq", "z_sq")
GROUP_FIELDS = LEAD_FIELDS
HISTORY_FIELDS = ("cells", "score", "below_005", "at_least_095")
LATEST_FIELDS = ("sensor_windows", "cells", "abs", "sq", "sigma", "sigma_sq", "z_sq")


def average_ranks(values: torch.Tensor) -> torch.Tensor:
    """Ranks 1..n of a one-dimensional tensor, with the average rank for tied values."""
    order = torch.argsort(values)
    _, counts = torch.unique_consecutive(values[order], return_counts=True)
    ends = torch.cumsum(counts, 0).double()
    mid = ends - (counts.double() - 1.0) / 2.0
    ranks = torch.empty(values.numel(), dtype=torch.float64, device=values.device)
    ranks[order] = torch.repeat_interleave(mid, counts)
    return ranks


def spearman(a: torch.Tensor, b: torch.Tensor) -> float:
    """Spearman rank correlation of two equally long one-dimensional tensors."""
    if a.numel() < 2:
        return math.nan
    ra, rb = average_ranks(a), average_ranks(b)
    ra -= ra.mean()
    rb -= rb.mean()
    denominator = torch.sqrt((ra * ra).sum() * (rb * rb).sum())
    return float((ra * rb).sum() / denominator) if denominator > 0 else math.nan


class Accumulator:
    """Sums of one checkpoint over one pass, in double precision on the device of the model."""

    def __init__(self, device, factor: float = 1.0, ranks: bool = True):
        z = lambda *s: torch.zeros(s, dtype=torch.float64, device=device)  # noqa: E731
        self.factor = float(factor)
        self.ranks = ranks
        self.lead = z(len(LEAD_FIELDS), config.HORIZON_STEPS)
        self.inside = z(2, len(LEVELS))
        self.bins = z(len(BIN_FIELDS), len(SCALE_EDGES))
        self.groups = z(len(GROUP_FIELDS), 3)
        self.history = z(len(HISTORY_FIELDS), len(GAP_EDGES))
        self.latest = z(len(LATEST_FIELDS), 2, len(SCORE_EDGES) - 1)
        self.sigma_values: list[torch.Tensor] = []
        self.abs_values: list[torch.Tensor] = []
        device = torch.device(device)
        self._quantiles = torch.tensor(QUANTILES, dtype=torch.float64, device=device)
        self._scale_inner = torch.tensor(SCALE_EDGES[1:], dtype=torch.float64, device=device)
        self._gap_inner = torch.tensor(GAP_EDGES[1:-1], dtype=torch.float64, device=device)
        self._score_inner = torch.tensor(SCORE_EDGES[1:-1], dtype=torch.float64, device=device)

    def add(self, forecast: torch.Tensor, sigma: torch.Tensor, score: torch.Tensor | None, target: torch.Tensor,
            valid: torch.Tensor, available: torch.Tensor, gap_steps: torch.Tensor, groups: torch.Tensor | None) -> None:
        """Add one batch: forecast, sigma, target and valid (B, H, N) in mph; score, available, gap_steps (B, P, N)."""
        v = valid.double()
        error = torch.where(valid, forecast - target, 0.0)
        abs_error = error.abs()
        sig = torch.where(valid, sigma, 1.0)
        z2 = (error / sig) ** 2
        inside = abs_error[..., None] <= self._quantiles * sig[..., None]
        inside_rescaled = abs_error[..., None] <= self._quantiles * (self.factor * sig[..., None])
        inside = inside & valid[..., None]
        inside_rescaled = inside_rescaled & valid[..., None]
        cells = {"cells": v, "abs": abs_error, "sq": error * error, "sigma": sigma * v, "sigma_sq": sigma * sigma * v,
                 "z_sq": z2 * v, "inside90": inside[..., COVER90].double(),
                 "inside90_rescaled": inside_rescaled[..., COVER90].double()}
        for i, name in enumerate(LEAD_FIELDS):
            self.lead[i] += cells[name].sum(dim=(0, 2))
        self.inside[0] += inside.sum(dim=(0, 1, 2)).double()
        self.inside[1] += inside_rescaled.sum(dim=(0, 1, 2)).double()

        flat_valid = valid.reshape(-1)
        bin_index = torch.bucketize(sigma.reshape(-1)[flat_valid], self._scale_inner, right=True)
        for i, name in enumerate(BIN_FIELDS):
            self.bins[i].index_add_(0, bin_index, cells[name].reshape(-1)[flat_valid])

        if groups is not None:
            for g in range(3):
                member = ((groups == g)[:, None, :] & valid).double()
                for i, name in enumerate(GROUP_FIELDS):
                    self.groups[i, g] += (cells[name] * member).sum()

        if score is not None:
            score = score.double()
            col = torch.where(available, 0, torch.bucketize(gap_steps.double(), self._gap_inner, right=True) + 1)
            col = col.reshape(-1)
            flat_score = score.reshape(-1)
            self.history[0].index_add_(0, col, torch.ones_like(flat_score))
            self.history[1].index_add_(0, col, flat_score)
            self.history[2].index_add_(0, col, (flat_score < 0.05).double())
            self.history[3].index_add_(0, col, (flat_score >= 0.95).double())

            latest = score[:, -1, :].contiguous()
            category = (available[:, -1, :].long() * (len(SCORE_EDGES) - 1)
                        + torch.bucketize(latest, self._score_inner, right=True))  # (B, N)
            has_valid = valid.any(dim=1).double()  # (B, N)
            flat_category = category.reshape(-1)
            view = self.latest.view(len(LATEST_FIELDS), -1)
            view[0].index_add_(0, flat_category, has_valid.reshape(-1))
            for i, name in enumerate(LATEST_FIELDS[1:], start=1):
                view[i].index_add_(0, flat_category, cells[name].sum(dim=1).reshape(-1))

        if self.ranks:
            self.sigma_values.append(sigma[valid].float())
            self.abs_values.append(abs_error[valid].float())

    def rank_correlation(self) -> float:
        if not self.ranks or not self.sigma_values:
            return math.nan
        value = spearman(torch.cat(self.sigma_values), torch.cat(self.abs_values))
        self.sigma_values, self.abs_values = [], []
        return value

    def totals(self) -> dict:
        lead = self.lead.sum(dim=1)
        n = float(lead[0])
        row = {"cells": int(n), "mae": float(lead[1]) / n, "rmse": math.sqrt(float(lead[2]) / n),
               "mean_sigma": float(lead[3]) / n, "rms_sigma": math.sqrt(float(lead[4]) / n),
               "rms_z": math.sqrt(float(lead[5]) / n)}
        row["rms_z_rescaled"] = row["rms_z"] / self.factor
        for k, level in enumerate(LEVELS):
            row[f"cover{int(100 * level)}"] = float(self.inside[0, k]) / n
            row[f"cover{int(100 * level)}_rescaled"] = float(self.inside[1, k]) / n
        return row


def _ratio(a: float, b: float) -> float:
    return a / b if b > 0 else math.nan


def _summary_fields(sums: torch.Tensor, fields: tuple[str, ...], j, factor: float) -> dict:
    s = {name: float(sums[i][j]) for i, name in enumerate(fields)}
    n = s["cells"]
    row = {"cells": int(n), "mae": _ratio(s["abs"], n), "rmse": math.sqrt(_ratio(s["sq"], n)) if n else math.nan,
           "mean_sigma": _ratio(s["sigma"], n), "rms_sigma": math.sqrt(_ratio(s["sigma_sq"], n)) if n else math.nan,
           "rms_z": math.sqrt(_ratio(s["z_sq"], n)) if n else math.nan}
    if "inside90" in s:
        row["cover90"] = _ratio(s["inside90"], n)
        row["cover90_rescaled"] = _ratio(s["inside90_rescaled"], n)
        row["rms_z_rescaled"] = row["rms_z"] / factor
    return row


def pass_label(p: ScorePass) -> tuple[str, str, str]:
    """(key, label, family) of a pass."""
    if p.condition is not None:
        return slug(p.condition.name), p.condition.name, p.condition.family
    return slug(p.level.name), p.level.name, "persistent"


def trace_sensor(draw: outages.OutageDraw, origins: np.ndarray, windows: int = TRACE_WINDOWS,
                 min_episode: int = TRACE_MIN_EPISODE) -> tuple[int, int, int] | None:
    """(sensor, first row, end row) of the episode chosen for the trace, or None.

    The lowest-index sensor with an out-of-service episode of at least
    min_episode steps that starts after the first window origin and ends before
    the origin of window `windows`; its first such episode.
    """
    first, last = int(origins[0]), int(origins[min(windows, len(origins)) - 1])
    out = draw.out[first - draw.start:last - draw.start]
    for sensor in range(out.shape[1]):
        column = np.concatenate([[False], out[:, sensor], [False]]).astype(np.int8)
        changes = np.flatnonzero(np.diff(column))
        for begin, end in zip(changes[::2], changes[1::2]):
            if begin > 0 and end < len(out) and end - begin >= min_episode:
                return sensor, first + int(begin), first + int(end)
    return None


class Trace:
    """Latest-step reliability, forecasts, sigma and targets of one sensor over the first windows of a pass."""

    def __init__(self, sensor: int, origins: np.ndarray, windows: int = TRACE_WINDOWS):
        self.sensor = sensor
        self.windows = min(windows, len(origins))
        self.origins = origins[:self.windows]
        self.parts: dict[str, list[np.ndarray]] = {k: [] for k in ("score", "available", "gap", "forecast", "sigma",
                                                                    "target", "valid")}

    def add(self, start: int, score, available, gap_steps, forecast, sigma, target, valid) -> None:
        stop = min(start + forecast.shape[0], self.windows)
        if start >= stop:
            return
        k = stop - start
        leads = [h - 1 for h in TRACE_LEADS]
        s = self.sensor
        self.parts["score"].append(score[:k, -1, s].double().cpu().numpy())
        self.parts["available"].append(available[:k, -1, s].cpu().numpy())
        self.parts["gap"].append(gap_steps[:k, -1, s].cpu().numpy())
        for name, tensor in (("forecast", forecast), ("sigma", sigma), ("target", target), ("valid", valid)):
            self.parts[name].append(tensor[:k][:, leads, s].cpu().numpy())

    def arrays(self) -> dict:
        out = {k: np.concatenate(v) for k, v in self.parts.items()}
        out["origins"] = self.origins
        out["leads"] = np.array(TRACE_LEADS)
        return out


@torch.inference_mode()
def run_pass(models: list, factors: list[float], ctx: Context, p: ScorePass, partition: str, device: str,
             ranks: bool = True, trace_model: int | None = None) -> tuple[list[Accumulator], Trace | None, dict]:
    """Recompute the forecasts of every model on one pass and accumulate the sums."""
    origins = ctx.prepared.windows(partition)
    std = torch.as_tensor(ctx.prepared.std + config.NORM_EPS, dtype=torch.float64, device=device)
    info: dict = {}
    gap_before = None
    trace = None
    if p.condition is not None:
        domain = masks.DOMAIN_TEST if partition == "test" else masks.DOMAIN_CHECK
        keys = [masks.window_key(domain, p.seed, p.condition, int(t)) for t in origins]
        source = window_removals(p.condition, ctx.generator, keys)
        rule, cond = group_rule(p.condition), p.condition
    else:
        draw = outages.draw_for_windows(ctx.outage_generator(), p.level, p.seed, ctx.prepared.native,
                                        ctx.prepared.gap, origins)
        source = lambda a, b, d=draw: (d.removal(origins[a:b]), None)  # noqa: E731
        rule, cond, gap_before = "availability", None, draw.gap_before
        if trace_model is not None:
            chosen = trace_sensor(draw, origins)
            if chosen is not None:
                trace = Trace(chosen[0], origins)
                info = {"sensor": chosen[0], "episode_first_row": chosen[1], "episode_end_row": chosen[2]}
    accs = [Accumulator(device, f, ranks) for f in factors]
    for start in range(0, len(origins), BATCH_SIZE):
        stop = min(start + BATCH_SIZE, len(origins))
        removal, affected = source(start, stop)
        batch = build_batch(ctx.prepared, origins[start:stop], removal, gap_before=gap_before).to(device)
        target = batch.target_raw.double()
        valid = batch.target_valid
        available = batch.x[..., 1] > 0.5
        gap_steps = torch.round(batch.x[..., 2].double() * config.GAP_CAP_STEPS)
        if rule == "affected":
            groups = torch.from_numpy(sensor_groups(cond, affected, ctx.near)).to(device)
        elif rule == "availability":
            groups = availability_groups(available)
        else:
            groups = None
        for index, (model, acc) in enumerate(zip(models, accs)):
            out = model(batch.x, batch.future_calendar, fallback=batch.fallback)
            forecast = destandardize(out["prediction"], ctx.prepared).double()
            sigma = torch.exp(out["log_scale"].double()) * std
            acc.add(forecast, sigma, out.get("reliability"), target, valid, available, gap_steps, groups)
            if trace is not None and index == trace_model:
                trace.add(start, out["reliability"], available, gap_steps, forecast, sigma, target, valid)
    return accs, trace, info


def fit_factors(models: list, ctx: Context, device: str, log=print) -> tuple[list[float], list[dict]]:
    """Maximum-likelihood multiplier of sigma per model on the calibration windows, every condition once."""
    passes = standard_passes(ctx.conditions, (FACTOR_SEED,))
    mean_z2 = [[] for _ in models]
    rows = []
    for p in passes:
        started = time.time()
        accs, _, _ = run_pass(models, [1.0] * len(models), ctx, p, "calibration", device, ranks=False)
        key, label, family = pass_label(p)
        for m, acc in enumerate(accs):
            t = acc.totals()
            mean_z2[m].append(t["rms_z"] ** 2)
            rows.append({"model_index": m, "pass": key, "label": label, "family": family, "draw": p.seed,
                         "cells": t["cells"], "mae": t["mae"], "rmse": t["rmse"], "rms_sigma": t["rms_sigma"],
                         "rms_z": t["rms_z"], "cover90": t["cover90"]})
        log(f"calibration windows {p.stem}: {time.time() - started:.1f} s")
    factors = [math.sqrt(float(np.mean(v))) for v in mean_z2]
    for r in rows:
        r["factor"] = factors[r["model_index"]]
    return factors, rows


def saved_mae(run_dir: Path, partition: str, p: ScorePass) -> float:
    path = Entry(run_dir, "best.pt", []).path(partition, p)
    return ErrorSums.load(path).summary()["mae"] if path.exists() else math.nan


def write_csv(path: Path, rows: list[dict]) -> None:
    fields: list[str] = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _clean(value):
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    return value


SUMMARY_FIELDS = ("mae", "rmse", "mean_sigma", "rms_sigma", "rms_z", "rms_z_rescaled", "cover50", "cover80",
                  "cover90", "cover95", "cover50_rescaled", "cover80_rescaled", "cover90_rescaled",
                  "cover95_rescaled", "spearman")


def summarize(rows: list[dict]) -> list[dict]:
    """Per pass: the draw mean of each seed, then mean and sample standard deviation over seeds."""
    order: list[tuple] = []
    per_seed: dict = {}
    for r in rows:
        key = (r["pass"], r["label"], r["family"])
        if key not in order:
            order.append(key)
        per_seed.setdefault(key, {}).setdefault(r["seed"], []).append(r)
    out = []
    for key in order:
        seeds = per_seed[key]
        row = {"pass": key[0], "label": key[1], "family": key[2], "seeds": len(seeds),
               "draws": len(next(iter(seeds.values())))}
        for f in SUMMARY_FIELDS:
            means = [float(np.mean([r[f] for r in rs])) for rs in seeds.values()]
            row[f"{f}_mean"] = float(np.mean(means))
            row[f"{f}_sd"] = float(np.std(means, ddof=1)) if len(means) > 1 else math.nan
        out.append(row)
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--runs", type=Path, nargs="+", required=True, help="FAR-GF-RC run directories (best.pt)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=5, help="test protocol seeds per controlled condition")
    parser.add_argument("--outage-draws", type=int, default=5, help="protocol seeds per persistent-outage level")
    parser.add_argument("--partition", default="test", choices=("test", "calibration"),
                        help="windows of the passes; calibration is for pipeline checks")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True, warn_only=True)
    runs = [Path(r) for r in args.runs]
    metas = [json.loads((r / "run.json").read_text()) for r in runs]
    networks = {m["network"] for m in metas}
    if len(networks) != 1 or any(m["model"] != "far-gf-rc" for m in metas):
        raise SystemExit("all runs must be FAR-GF-RC runs on one network")
    if args.partition == "test":
        from .run_queue import running_queue
        for r in runs:
            for parent in r.resolve().parents:
                if (parent / "queue").is_dir():
                    active = running_queue(parent / "queue")
                    if active is not None:
                        raise SystemExit(f"a run queue is active (process {active}); the test windows are used "
                                         "only after the queue has finished or has been stopped")
    started = time.time()
    ctx = Context(networks.pop(), args.data_dir)
    seeds = [int(m["seed"]) for m in metas]
    models = [load_model(Entry(r, "best.pt", []), ctx, args.device) for r in runs]
    log = lambda m: print(m, flush=True)  # noqa: E731

    factors, factor_rows = fit_factors(models, ctx, args.device, log)
    for r in factor_rows:
        r["seed"] = seeds[r.pop("model_index")]
    log("factors: " + ", ".join(f"seed {s} {f:.4f}" for s, f in zip(seeds, factors)))

    passes = standard_passes(ctx.conditions, config.TEST_PROTOCOL_SEEDS[:args.draws])
    passes += outage_passes(outages.LEVELS, config.TEST_PROTOCOL_SEEDS[:args.outage_draws])
    trace_model = seeds.index(TRACE_TRAINING_SEED) if TRACE_TRAINING_SEED in seeds else 0
    pass_rows, lead_rows, group_rows, bin_rows, history_rows, latest_rows = [], [], [], [], [], []
    trace_arrays, trace_info = None, {}
    worst = 0.0
    for p in passes:
        t0 = time.time()
        key, label, family = pass_label(p)
        wants_trace = p.level is not None and p.level.name == TRACE_LEVEL and p.seed == TRACE_DRAW
        accs, trace, info = run_pass(models, factors, ctx, p, args.partition, args.device,
                                     trace_model=trace_model if wants_trace else None)
        if trace is not None:
            trace_arrays = trace.arrays()
            trace_info = {**info, "training_seed": seeds[trace_model], "level": TRACE_LEVEL, "draw": TRACE_DRAW,
                          "partition": args.partition}
        for seed, run_dir, acc, factor in zip(seeds, runs, accs, factors):
            base = {"seed": seed, "pass": key, "label": label, "family": family, "draw": p.seed}
            totals = acc.totals()
            reference = saved_mae(run_dir, args.partition, p)
            difference = abs(totals["mae"] - reference) / reference if reference == reference else math.nan
            if difference == difference:
                worst = max(worst, difference)
            pass_rows.append({**base, **totals, "spearman": acc.rank_correlation(), "factor": factor,
                              "mae_saved": reference, "mae_relative_difference": difference})
            for h in range(config.HORIZON_STEPS):
                lead_rows.append({**base, "lead": h + 1, **_summary_fields(acc.lead, LEAD_FIELDS, h, factor)})
            if family != "iid":
                for g in range(3):
                    if acc.groups[0, g] > 0:
                        group_rows.append({**base, "group": g, "group_name": GROUP_NAMES[family][g],
                                           **_summary_fields(acc.groups, GROUP_FIELDS, g, factor)})
            for j in range(len(SCALE_EDGES)):
                high = SCALE_EDGES[j + 1] if j + 1 < len(SCALE_EDGES) else math.inf
                bin_rows.append({**base, "sigma_low": SCALE_EDGES[j], "sigma_high": high,
                                 **_summary_fields(acc.bins, BIN_FIELDS, j, factor)})
            for j in range(len(GAP_EDGES)):
                n = float(acc.history[0, j])
                history_rows.append({**base, "kind": "available" if j == 0 else "unavailable",
                                     "gap_low": "" if j == 0 else GAP_EDGES[j - 1],
                                     "gap_high": "" if j == 0 else GAP_EDGES[j] - 1, "cells": int(n),
                                     "mean_score": _ratio(float(acc.history[1, j]), n),
                                     "share_below_005": _ratio(float(acc.history[2, j]), n),
                                     "share_at_least_095": _ratio(float(acc.history[3, j]), n)})
            for a in range(2):
                for j in range(len(SCORE_EDGES) - 1):
                    s = {name: float(acc.latest[i, a, j]) for i, name in enumerate(LATEST_FIELDS)}
                    n = s["cells"]
                    latest_rows.append({**base, "latest_available": a, "score_low": SCORE_EDGES[j],
                                        "score_high": SCORE_EDGES[j + 1], "sensor_windows": int(s["sensor_windows"]),
                                        "cells": int(n), "mae": _ratio(s["abs"], n),
                                        "rmse": math.sqrt(_ratio(s["sq"], n)) if n else math.nan,
                                        "mean_sigma": _ratio(s["sigma"], n),
                                        "rms_sigma": math.sqrt(_ratio(s["sigma_sq"], n)) if n else math.nan,
                                        "rms_z": math.sqrt(_ratio(s["z_sq"], n)) if n else math.nan})
        log(f"pass {p.stem}: {time.time() - t0:.1f} s, largest relative MAE difference so far {worst:.2e}")

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("factors", factor_rows), ("passes", pass_rows), ("leads", lead_rows), ("groups", group_rows),
                       ("scale_bins", bin_rows), ("history_reliability", history_rows),
                       ("latest_reliability", latest_rows), ("summary", summarize(pass_rows))):
        write_csv(out / f"{name}.csv", rows)
    if trace_arrays is not None:
        np.savez_compressed(out / "trace.npz", **trace_arrays)
        (out / "trace.json").write_text(json.dumps(trace_info, indent=2))
    status = {"partition": args.partition, "runs": [r.as_posix() for r in runs], "seeds": seeds,
              "factors": dict(zip(map(str, seeds), factors)), "passes": len(passes),
              "largest_relative_mae_difference": worst, "trace": trace_info or None,
              "device": args.device, "torch": torch.__version__,
              "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() and args.device.startswith("cuda")
              else "", "minutes": (time.time() - started) / 60.0}
    (out / "status.json").write_text(json.dumps({k: _clean(v) for k, v in status.items()}, indent=2))
    log(f"finished: {len(passes)} passes, largest relative MAE difference {worst:.2e}, results in {out}")


if __name__ == "__main__":
    main()
