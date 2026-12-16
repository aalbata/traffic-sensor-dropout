"""Numbers behind the tables, figures and text of the study, computed from the saved error sums.

The runs and scoring passes are those of sensordrop.plan; a block enters only when
its scoring job is complete. For every run, checkpoint, pass and mask draw the
error sums give MAE, RMSE, MAPE and WMAPE over natively valid target cells, the
MAE per forecast lead and the MAE per sensor group. The RMSE per sensor group is
given for the runs of the main comparison under TT and GC failure, with their
selected checkpoint. Per training seed the metrics are averaged over the mask
draws, and per model they are summarized by the mean and the sample standard
deviation over seeds.

Paired comparisons use the crossed seed-by-draw analysis of sensordrop.analysis on
the per-draw MAE, with difference = other run minus reference run. Holm
correction applies within the two confirmatory families: on PEMS-BAY, FAR-GF-RC
against Graph WaveNet and against the causal fill followed by Graph WaveNet in
the ten conditions, with DCRNN added when its block is complete; on METR-LA,
FAR-GF-RC against Graph WaveNet. Every other comparison is descriptive: MS-GRU,
the persistent outages, the checkpoint-selection sensitivity and the ablations
(variant minus the FAR-GF-RC of the main comparison, per condition and per
failure family). Held-out runs are compared in the same way as the ablations
when they have the seeds of the main comparison; with fewer seeds only their
per-seed differences are given (held_out.csv).

Files written to --out:
  metrics.csv         one row per run, checkpoint, pass and mask draw
  seed_metrics.csv    the same averaged over mask draws, per training seed
  summary.csv         mean and standard deviation over training seeds
  comparisons.csv     paired comparisons: mean difference, 95% interval, t, p,
                      Holm-adjusted p, spread over mask draws, variance components
  recommendation.csv  the recommendation rule per network and failure family
  held_out.csv        held-out failure conditions against the main FAR-GF-RC, per seed
  training.csv        per training run: epochs, continuation, best epoch, budget
                      criterion at both budgets, epoch time, wall time in the queue
  efficiency.csv      the efficiency measurements, when present: medians over the rounds,
                      with the smallest and largest round as <column>_min and <column>_max
  efficiency_rounds.csv  one row per model, sensor count and round of the efficiency
                      measurement, with the GPU clock, power state and temperature
                      recorded after the training and the inference timings
  status.json         blocks included and excluded, files read, GPU hours of the queue
  values.json         named values for the text
Test-set results are computed only when no run queue is active in the runs folder.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import budget, config, outages, plan
from .analysis import crossed_comparison, holm
from .curriculum import _EXCLUDED as HELD_OUT_CONDITIONS
from .evaluate import ErrorSums

REFERENCE = "far-gf-rc"
CONFIRMATORY = {"pems-bay": ("graph-wavenet", "fill-gwn", "dcrnn"), "metr-la": ("graph-wavenet",)}
GRAPH_BASELINES = ("graph-wavenet", "fill-gwn", "dcrnn")
FAILURE_FAMILIES = ("iid", "tt", "gc")
FAMILIES = ("clean",) + FAILURE_FAMILIES
GROUP_NAMES = {
    "gc": ("failed", "boundary", "unaffected"),
    "tt": ("failed", "", "operational"),
    "clean": ("currently out", "recently out", "fully observed"),
    "persistent": ("currently out", "recently out", "fully observed"),
    "iid": ("", "", ""),
}
METRICS = ("mae", "rmse", "mape", "wmape")
LEADS = tuple(range(1, config.HORIZON_STEPS + 1))
SEED_COLUMNS = (METRICS + tuple(f"mae_lead{h}" for h in LEADS) + tuple(f"mae_group{g}" for g in range(3))
                + tuple(f"rmse_group{g}" for g in range(3)))
ALPHA = 0.05
ROLES = {"A": "main", "D": "main", "F": "main", "B": "ablation", "C": "held-out"}


def slug(name: str) -> str:
    return name.lower().replace("/", "-")


@dataclass(frozen=True)
class RunInfo:
    """One training run of the plan."""

    block: str
    role: str
    network: str
    model: str
    variant: str
    seed: int
    run: str
    path: Path


def run_info(job: plan.TrainJob, runs_dir: Path) -> RunInfo:
    variant = job.tag or (job.curriculum if job.curriculum != "progressive" else "")
    path = job.run_dir(runs_dir)
    return RunInfo(job.block, ROLES[job.block], job.network, job.model, variant, job.seed, path.parent.name, path)


def pass_order(network: str) -> list[tuple[str, str, str]]:
    """(key, label, family) of the ten conditions and the three persistent-outage levels, in their fixed order."""
    conds = [(slug(c.name), c.name, c.family) for c in config.conditions(config.DATASETS[network]["nodes"])]
    return conds + [(slug(level.name), level.name, "persistent") for level in outages.LEVELS]


def error_metrics(sums: ErrorSums, group_rmse: bool) -> dict:
    """MAE, RMSE, MAPE (%), WMAPE (%), cells, MAE per lead and per sensor group from one pass.

    The RMSE per sensor group is computed when group_rmse is true and is NaN otherwise.
    """
    n = sums.count.sum()
    row = {"mae": sums.abs_error.sum() / n, "rmse": math.sqrt(sums.sq_error.sum() / n),
           "mape": 100.0 * sums.ape.sum() / n, "wmape": 100.0 * sums.abs_error.sum() / sums.target.sum(),
           "cells": int(n)}
    lead_abs, lead_n = sums.abs_error.sum(axis=1), sums.count.sum(axis=1)
    for h in LEADS:
        row[f"mae_lead{h}"] = lead_abs[h - 1] / lead_n[h - 1]
    for g in range(3):
        cells = sums.group_count[g].sum()
        row[f"mae_group{g}"] = sums.group_abs[g].sum() / cells if cells > 0 else math.nan
        row[f"cells_group{g}"] = int(cells)
    for g in range(3):
        cells = sums.group_count[g].sum()
        row[f"rmse_group{g}"] = math.sqrt(sums.group_sq[g].sum() / cells) if group_rmse and cells > 0 else math.nan
    return {k: float(v) if isinstance(v, (float, np.floating)) else v for k, v in row.items()}


def _mean(values) -> float:
    values = [v for v in values if not math.isnan(v)]
    return float(np.mean(values)) if values else math.nan


def _sd(values) -> float:
    values = [v for v in values if not math.isnan(v)]
    return float(np.std(values, ddof=1)) if len(values) >= 2 else math.nan


class Results:
    """The per-draw metrics of every scored run and the analyses built on them."""

    def __init__(self, runs_dir: Path, partition: str = "test", check: bool = False):
        self.runs_dir = Path(runs_dir)
        self.partition = partition
        self.folder = "test" if partition == "test" else f"check_{partition}"
        self.check = check
        self.jobs = plan.jobs(check=check, epochs=2 if check else config.EPOCHS)
        self.rows: list[dict] = []
        self.included: list[str] = []
        self.excluded: list[str] = []
        self.files = 0
        self.mae: dict = {}  # (network, run, checkpoint, pass) -> {seed: {draw: mae}}
        self.info: dict[tuple[str, str], RunInfo] = {}  # (network, run) -> info of one of its seeds

    # ------------------------------------------------------------------ collection
    def collect(self) -> None:
        from .score import outage_passes, standard_passes
        for job in self.jobs:
            if not isinstance(job, plan.ScoreJob):
                continue
            if job.partition != self.partition:
                raise ValueError(f"{job.name}: this plan scores the {job.partition} windows, not the {self.partition} "
                                 "windows (the pipeline-check plan, --check, scores the calibration windows)")
            if not job.done(self.runs_dir):
                self.excluded.append(job.block)
                continue
            self.included.append(job.block)
            conds = config.conditions(config.DATASETS[job.network]["nodes"])
            draws = config.TEST_PROTOCOL_SEEDS[:job.draws]
            main = standard_passes(conds, draws) + outage_passes(outages.LEVELS,
                                                                 config.TEST_PROTOCOL_SEEDS[:job.outage_draws])
            alt = standard_passes(conds, draws)
            alt_dirs = {j.run_dir(self.runs_dir) for j in job.alt_runs}
            for train_job in job.runs:
                info = run_info(train_job, self.runs_dir)
                self.info.setdefault((info.network, info.run), info)
                self._read(info, "best", main)
                if info.path in alt_dirs:
                    self._read(info, "best_alt", alt)

    def _read(self, info: RunInfo, checkpoint: str, passes) -> None:
        for p in passes:
            path = info.path / self.folder / checkpoint / f"{p.stem}.npz"
            name = p.condition.name if p.condition is not None else p.level.name
            family = p.condition.family if p.condition is not None else "persistent"
            sums = ErrorSums.load(path)
            group_rmse = info.role == "main" and checkpoint == "best" and family in ("tt", "gc")
            if group_rmse and sums.group_sq is None:
                raise ValueError(f"{path} has no squared errors per sensor group; score this run again")
            metrics = error_metrics(sums, group_rmse)
            self.files += 1
            row = {"network": info.network, "block": info.block, "role": info.role, "run": info.run,
                   "model": info.model, "variant": info.variant, "seed": info.seed, "checkpoint": checkpoint,
                   "pass": slug(name), "label": name, "family": family, "draw": p.seed, **metrics}
            self.rows.append(row)
            key = (info.network, info.run, checkpoint, slug(name))
            self.mae.setdefault(key, {}).setdefault(info.seed, {})[p.seed] = metrics["mae"]

    # ------------------------------------------------------------------ aggregation
    def seed_rows(self) -> list[dict]:
        groups = defaultdict(list)
        for r in self.rows:
            groups[(r["network"], r["block"], r["role"], r["run"], r["model"], r["variant"], r["checkpoint"],
                    r["pass"], r["label"], r["family"], r["seed"])].append(r)
        out = []
        for key, rows in groups.items():
            names = ("network", "block", "role", "run", "model", "variant", "checkpoint", "pass", "label", "family",
                     "seed")
            row = dict(zip(names, key))
            row["draws"] = len(rows)
            for c in SEED_COLUMNS:
                row[c] = _mean([r[c] for r in rows])
            out.append(row)
        return out

    def summary_rows(self, seed_rows: list[dict]) -> list[dict]:
        groups = defaultdict(list)
        for r in seed_rows:
            groups[(r["network"], r["block"], r["role"], r["run"], r["model"], r["variant"], r["checkpoint"],
                    r["pass"], r["label"], r["family"])].append(r)
        out = []
        for key, rows in groups.items():
            names = ("network", "block", "role", "run", "model", "variant", "checkpoint", "pass", "label", "family")
            row = dict(zip(names, key))
            row["seeds"] = len(rows)
            row["draws"] = rows[0]["draws"]
            for c in SEED_COLUMNS:
                values = [r[c] for r in rows]
                row[f"{c}_mean"] = _mean(values)
                row[f"{c}_sd"] = _sd(values)
            out.append(row)
        return out

    # ------------------------------------------------------------------ comparisons
    def _matrix(self, network: str, run: str, checkpoint: str, passes: list[str]) -> tuple[list, list, np.ndarray]:
        """Per-draw MAE averaged over the given passes, as (seeds, draws, matrix seeds x draws)."""
        tables = [self.mae[(network, run, checkpoint, p)] for p in passes]
        seeds = sorted(tables[0])
        draws = sorted(tables[0][seeds[0]])
        for t in tables:
            if sorted(t) != seeds or any(sorted(t[s]) != draws for s in seeds):
                raise ValueError(f"{network} {run} {checkpoint}: passes {passes} differ in seeds or draws")
        matrix = np.array([[np.mean([t[s][k] for t in tables]) for k in draws] for s in seeds])
        return seeds, draws, matrix

    def has(self, network: str, run: str, checkpoint: str = "best", pass_key: str = "clean") -> bool:
        return (network, run, checkpoint, pass_key) in self.mae

    def compare(self, kind: str, network: str, reference: tuple[str, str], other: tuple[str, str],
                passes: list[str], label: str, holm_family: str = "", key: str = "") -> dict:
        """Crossed comparison of other minus reference on the per-draw MAE (averaged over `passes`).

        key names the comparison in the output; by default the single pass, or the label for several.
        """
        seeds_r, draws_r, ref = self._matrix(network, reference[0], reference[1], passes)
        seeds_o, draws_o, oth = self._matrix(network, other[0], other[1], passes)
        if seeds_r != seeds_o or draws_r != draws_o:
            raise ValueError(f"{network}: {reference} and {other} differ in seeds or draws on {passes}")
        d = oth - ref
        row = {"kind": kind, "holm_family": holm_family, "network": network, "reference": reference[0],
               "reference_checkpoint": reference[1], "other": other[0], "other_checkpoint": other[1],
               "pass": key or (passes[0] if len(passes) == 1 else label), "label": label, "seeds": d.shape[0],
               "draws": d.shape[1], "mae_reference": float(ref.mean()), "mae_other": float(oth.mean()),
               "mean": float(d.mean()), "relative_percent": float(100.0 * d.mean() / ref.mean())}
        per_draw = d.mean(axis=0)
        row.update({"draw_min": float(per_draw.min()), "draw_median": float(np.median(per_draw)),
                    "draw_max": float(per_draw.max()),
                    "share_reference_better": float((per_draw > 0).mean()),
                    "share_other_better": float((per_draw < 0).mean())})
        if d.shape[0] >= 2:
            c = crossed_comparison(d)
            row.update({"low": c.low, "high": c.high, "t": c.t, "df": c.df, "p": c.p, "variance_source": c.source,
                        "var_seed": c.seed_component, "var_draw": c.draw_component,
                        "var_residual": c.residual_component})
        else:
            row.update({k: math.nan for k in ("low", "high", "t", "df", "p", "var_seed", "var_draw",
                                              "var_residual")})
            row["variance_source"] = ""
        row["p_holm"] = math.nan
        return row

    def comparisons(self) -> list[dict]:
        rows: list[dict] = []
        for network in ("pems-bay", "metr-la"):
            if not self.has(network, REFERENCE):
                continue
            order = pass_order(network)
            conditions = [(k, lab) for k, lab, fam in order if fam != "persistent"]
            levels = [(k, lab) for k, lab, fam in order if fam == "persistent"]
            models = sorted({info.run for (net, _), info in self.info.items() if net == network
                             and info.role == "main" and info.run != REFERENCE})
            family = f"confirmatory {network}"
            for baseline in CONFIRMATORY[network]:
                if baseline in models:
                    rows += [self.compare("confirmatory", network, (REFERENCE, "best"), (baseline, "best"), [k], lab,
                                          family) for k, lab in conditions]
            for model in models:
                if model not in CONFIRMATORY[network]:
                    rows += [self.compare("descriptive", network, (REFERENCE, "best"), (model, "best"), [k], lab)
                             for k, lab in conditions]
                if self.has(network, model, "best", levels[0][0]) and self.has(network, REFERENCE, "best",
                                                                                 levels[0][0]):
                    rows += [self.compare("persistent", network, (REFERENCE, "best"), (model, "best"), [k], lab)
                             for k, lab in levels]
            if self.has(network, REFERENCE, "best_alt"):
                rows += [self.compare("checkpoint", network, (REFERENCE, "best"), (REFERENCE, "best_alt"), [k], lab)
                         for k, lab in conditions]
                for model in models:
                    if self.has(network, model, "best_alt"):
                        rows += [self.compare("checkpoint", network, (model, "best"), (model, "best_alt"), [k], lab)
                                 for k, lab in conditions]
                        rows += [self.compare("checkpoint", network, (REFERENCE, "best_alt"), (model, "best_alt"),
                                              [k], lab) for k, lab in conditions]
            reference_seeds = sorted(self.mae[(network, REFERENCE, "best", "clean")])
            for role, kind in (("ablation", "ablation"), ("held-out", "held-out")):
                variants = sorted({info.run for (net, _), info in self.info.items() if net == network
                                   and info.role == role})
                for variant in variants:
                    if sorted(self.mae.get((network, variant, "best", "clean"), {})) != reference_seeds:
                        continue  # fewer seeds than the main comparison: per-seed rows only
                    rows += [self.compare(kind, network, (REFERENCE, "best"), (variant, "best"), [k], lab)
                             for k, lab in conditions]
                    for fam in FAMILIES:
                        keys = [k for k, _, f in order if f == fam]
                        rows.append(self.compare(kind, network, (REFERENCE, "best"), (variant, "best"), keys,
                                                 f"family-{fam}", key=f"family-{fam}"))
        for family in sorted({r["holm_family"] for r in rows if r["holm_family"]}):
            members = [r for r in rows if r["holm_family"] == family]
            p = [r["p"] for r in members]
            if all(not math.isnan(v) for v in p):
                for r, adjusted in zip(members, holm(p)):
                    r["p_holm"] = float(adjusted)
            for r in members:
                r["holm_size"] = len(members)
        for r in rows:
            r.setdefault("holm_size", 0)
        return rows

    # ------------------------------------------------------------------ held-out conditions
    def held_out_rows(self) -> list[dict]:
        rows = []
        for (network, run), info in sorted(self.info.items()):
            if info.role != "held-out":
                continue
            conds = config.conditions(config.DATASETS[network]["nodes"])
            excluded = set(HELD_OUT_CONDITIONS[info.variant])
            for index, cond in enumerate(conds):
                key = slug(cond.name)
                variant = self.mae[(network, run, "best", key)]
                main = self.mae.get((network, REFERENCE, "best", key), {})
                for seed in sorted(variant):
                    if seed not in main:
                        continue
                    draws = sorted(variant[seed])
                    if sorted(main[seed]) != draws:
                        raise ValueError(f"{run} seed {seed}: draws differ from the main FAR-GF-RC on {key}")
                    mae_v = float(np.mean([variant[seed][k] for k in draws]))
                    mae_m = float(np.mean([main[seed][k] for k in draws]))
                    rows.append({"network": network, "run": run, "variant": info.variant, "seed": seed,
                                 "pass": key, "label": cond.name, "family": cond.family,
                                 "held_out": index in excluded, "draws": len(draws), "mae_variant": mae_v,
                                 "mae_main": mae_m, "difference": mae_v - mae_m,
                                 "relative_percent": 100.0 * (mae_v - mae_m) / mae_m})
        return rows

    # ------------------------------------------------------------------ recommendation rule
    def recommendation_rows(self, summary: list[dict], comparisons: list[dict]) -> list[dict]:
        mean = {(r["network"], r["run"], r["pass"]): r["mae_mean"] for r in summary
                if r["role"] == "main" and r["checkpoint"] == "best"}
        rows = []
        for network in ("pems-bay", "metr-la"):
            if (network, REFERENCE, "clean") not in mean:
                continue
            order = pass_order(network)
            baselines = sorted({run for (net, run, _) in mean if net == network and run != REFERENCE})
            confirm = {(r["other"], r["pass"]): r for r in comparisons
                       if r["kind"] == "confirmatory" and r["network"] == network}
            for fam in FAILURE_FAMILIES:
                keys = [(k, lab) for k, lab, f in order if f == fam]
                lowest_all, established = True, []
                best_per_condition = []
                for k, lab in keys:
                    far = mean[(network, REFERENCE, k)]
                    others = {b: mean[(network, b, k)] for b in baselines}
                    lowest = far < min(others.values()) if others else True
                    lowest_all &= lowest
                    best_per_condition.append(min([(far, REFERENCE)] + [(v, b) for b, v in others.items()])[1])
                    tests = [confirm[(b, k)] for b in CONFIRMATORY[network] if (b, k) in confirm]
                    if tests and all(t["mean"] > 0 and t["p_holm"] < ALPHA for t in tests):
                        established.append(lab)
                if lowest_all and len(established) == len(keys):
                    outcome = "recommended"
                elif lowest_all:
                    outcome = "lowest mean MAE in every condition, not established in all"
                else:
                    outcome = "not the lowest mean MAE in every condition"
                averages = {m: float(np.mean([mean[(network, m, k)] for k, _ in keys]))
                            for m in [REFERENCE] + baselines}
                best_family = min(averages, key=averages.get)
                lower_all, not_worse_all = [], []
                for b in baselines:
                    if b not in GRAPH_BASELINES:
                        continue
                    lower = [mean[(network, b, k)] <= mean[(network, REFERENCE, k)] for k, _ in keys]
                    # not significantly worse: no Holm-significant difference in favor of FAR-GF-RC
                    not_worse = [low or ((b, k) in confirm and not (confirm[(b, k)]["mean"] > 0
                                                                     and confirm[(b, k)]["p_holm"] < ALPHA))
                                 for low, (k, _) in zip(lower, keys)]
                    if all(lower):
                        lower_all.append(b)
                    if all(not_worse):
                        not_worse_all.append(b)
                rows.append({"network": network, "family": fam, "outcome": outcome,
                             "far_lowest_in_every_condition": lowest_all,
                             "conditions_established": ";".join(established),
                             "lowest_per_condition": ";".join(best_per_condition),
                             "lowest_family_average": best_family,
                             "family_average_mae": json.dumps({m: round(v, 6) for m, v in averages.items()}),
                             "graph_baselines_lower_in_every_condition": ";".join(lower_all),
                             "graph_baselines_not_significantly_worse_in_every_condition": ";".join(not_worse_all)})
        return rows

    # ------------------------------------------------------------------ training runs and queue
    def training_rows(self) -> list[dict]:
        wall = defaultdict(float)
        queue_log = self.runs_dir / "queue" / "queue_log.csv"
        if queue_log.exists():
            for r in csv.DictReader(open(queue_log, newline="", encoding="utf-8")):
                wall[r["name"].split(", continued")[0]] += float(r["seconds"])
        rows = []
        for job in self.jobs:
            if not isinstance(job, plan.TrainJob):
                continue
            info = run_info(job, self.runs_dir)
            row = {"block": info.block, "role": info.role, "network": info.network, "run": info.run,
                   "model": info.model, "variant": info.variant, "seed": info.seed}
            meta_path, done_path, log_path = (info.path / "run.json", info.path / "done.json",
                                              info.path / "log.csv")
            if not meta_path.exists():
                rows.append({**row, "status": "not started"})
                continue
            meta = json.loads(meta_path.read_text())
            done = json.loads(done_path.read_text()) if done_path.exists() else None
            log = list(csv.DictReader(open(log_path, newline=""))) if log_path.exists() else []
            base = int(meta["epochs"])
            row.update({"status": "finished" if done else "running or stopped", "parameters": meta["parameters"],
                        "budget_epochs": base, "continued_to": meta.get("extended_epochs", ""),
                        "epochs_trained": len(log), "best_epoch": done["best_epoch"] if done else "",
                        "best_selection_mae": done["best"] if done else "",
                        "best_alt_epoch": done["best_alt_epoch"] if done else "",
                        "median_epoch_seconds": statistics.median(float(r["epoch_seconds"]) for r in log)
                        if log else "", "queue_hours": wall.get(job.name, 0.0) / 3600.0})
            selection = [float(r["selection_mae"]) for r in log]
            for label, epochs in (("budget", base), ("continued", meta.get("extended_epochs"))):
                if epochs and len(selection) >= epochs:
                    falling, earlier, final = budget.falling(selection[:epochs], last=budget.check_window(base))
                    row.update({f"{label}_still_falling": falling, f"{label}_lowest_before": earlier,
                                f"{label}_lowest_last": final})
            rows.append(row)
        return rows

    def queue_hours(self) -> dict:
        queue_log = self.runs_dir / "queue" / "queue_log.csv"
        if not queue_log.exists():
            return {}
        totals = defaultdict(float)
        for r in csv.DictReader(open(queue_log, newline="", encoding="utf-8")):
            totals[r["block"]] += float(r["seconds"]) / 3600.0
        return {"total": sum(totals.values()), **{f"block_{b}": v for b, v in sorted(totals.items())}}

    def efficiency_rows(self, records: str = "measurements") -> list[dict]:
        """Rows of the efficiency file: the reported measurements, or with records="round_records" every round."""
        rows = []
        for job in self.jobs:
            if isinstance(job, plan.EfficiencyJob) and job.output(self.runs_dir).exists():
                data = json.loads(job.output(self.runs_dir).read_text())
                for m in data.get(records, []):
                    row = flat_measurement(m)
                    row.update({"gpu": data.get("gpu", ""), "torch": data.get("torch", ""),
                                "driver": data.get("driver", "")})
                    rows.append(row)
        return rows


def flat_measurement(m: dict) -> dict:
    """One efficiency record without nested values: GPU states as <phase>_<field>, and times also in ms."""
    row = {k: v for k, v in m.items() if not isinstance(v, (dict, list))}
    for phase in ("gpu_after_training", "gpu_after_inference"):
        state = m.get(phase)
        if isinstance(state, dict):
            for k, v in state.items():
                row[f"{phase}_{k}"] = v
        elif isinstance(state, list):
            row[phase] = " ".join(str(v) for v in state)
    for suffix in ("", "_min", "_max"):
        if f"inference_batch32_s{suffix}" in m:
            row[f"inference_batch32_ms{suffix}"] = 1000.0 * m[f"inference_batch32_s{suffix}"]
    row["train_step_ms"] = 1000.0 * m["train_step_s"]
    return row


def values_from(summary: list[dict], comparisons: list[dict], recommendation: list[dict], training: list[dict],
                hours: dict, efficiency: list[dict]) -> dict:
    """Named values for the text: <network>.<run>.<pass>.<metric>.mean|sd, cmp.*, rec.*, training.*, gpu_hours.*"""
    values: dict = {}
    for r in summary:
        prefix = f"{r['network']}.{r['run']}.{r['pass']}" + ("" if r["checkpoint"] == "best" else ".alt")
        for c in METRICS + ("mae_lead3", "mae_lead6", "mae_lead12", "mae_group0", "mae_group1", "mae_group2"):
            values[f"{prefix}.{c}.mean"] = r[f"{c}_mean"]
            values[f"{prefix}.{c}.sd"] = r[f"{c}_sd"]
    for r in comparisons:
        ref = r["reference"] + ("" if r["reference_checkpoint"] == "best" else ".alt")
        oth = r["other"] + ("" if r["other_checkpoint"] == "best" else ".alt")
        prefix = f"cmp.{r['kind']}.{r['network']}.{oth}-vs-{ref}.{r['pass']}"
        for f in ("mean", "low", "high", "p", "p_holm", "relative_percent", "draw_min", "draw_max",
                  "share_reference_better", "mae_reference", "mae_other"):
            values[f"{prefix}.{f}"] = r[f]
    for r in recommendation:
        values[f"rec.{r['network']}.{r['family']}.outcome"] = r["outcome"]
        values[f"rec.{r['network']}.{r['family']}.lowest"] = r["lowest_family_average"]
    finished = [r for r in training if r.get("status") == "finished"]
    values["training.runs_finished"] = len(finished)
    values["training.runs_continued"] = sum(1 for r in finished if r.get("continued_to"))
    values["training.runs_still_falling_after_continuation"] = sum(1 for r in finished
                                                                   if r.get("continued_still_falling") is True)
    for k, v in hours.items():
        values[f"gpu_hours.{k}"] = v
    for r in efficiency:
        for f in ("parameters", "epoch_minutes", "inference_batch32_ms", "single_window_ms",
                  "peak_gpu_memory_training_mib", "peak_gpu_memory_inference_batch32_mib", "train_step_ms"):
            for suffix in ("", "_min", "_max"):
                if f + suffix in r:
                    values[f"eff.{r['model']}.{r['sensors']}.{f}{suffix}"] = r[f + suffix]
    return values


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("")
        return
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


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--partition", default="test", choices=("test", "calibration"))
    parser.add_argument("--check", action="store_true",
                        help="the pipeline-check plan (one seed, two epochs, calibration windows)")
    args = parser.parse_args(argv)
    if args.partition == "test":
        from .run_queue import running_queue
        active = running_queue(Path(args.runs_dir).resolve() / "queue")
        if active is not None:
            raise SystemExit(f"a run queue is active (process {active}); test results are computed only after "
                             "the queue has finished or has been stopped")
    results = Results(args.runs_dir, args.partition, args.check)
    results.collect()
    seed_rows = results.seed_rows()
    summary = results.summary_rows(seed_rows)
    comparisons = results.comparisons()
    recommendation = results.recommendation_rows(summary, comparisons)
    held_out = results.held_out_rows()
    training = results.training_rows()
    efficiency = results.efficiency_rows()
    efficiency_rounds = results.efficiency_rows("round_records")
    hours = results.queue_hours()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("metrics", results.rows), ("seed_metrics", seed_rows), ("summary", summary),
                       ("comparisons", comparisons), ("recommendation", recommendation), ("held_out", held_out),
                       ("training", training), ("efficiency", efficiency),
                       ("efficiency_rounds", efficiency_rounds)):
        write_csv(out / f"{name}.csv", rows)
    status = {"runs_dir": Path(args.runs_dir).as_posix(), "partition": args.partition, "check": args.check,
              "blocks_included": results.included, "blocks_excluded": results.excluded,
              "files_read": results.files, "gpu_hours": hours,
              "holm_family_sizes": {f: sum(1 for r in comparisons if r["holm_family"] == f)
                                    for f in sorted({r["holm_family"] for r in comparisons if r["holm_family"]})}}
    (out / "status.json").write_text(json.dumps(status, indent=2))
    values = values_from(summary, comparisons, recommendation, training, hours, efficiency)
    (out / "values.json").write_text(json.dumps({k: _clean(v) for k, v in sorted(values.items())}, indent=1))
    print(f"blocks included {results.included}, excluded {results.excluded}; {results.files} files read; "
          f"{len(comparisons)} comparisons; results in {out}")


if __name__ == "__main__":
    main()
