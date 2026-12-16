"""LaTeX tables of the study, written from the files of sensordrop.results.

Each table is a complete table environment (caption, label, booktabs rules and a
note on what each column measures and in which unit), written to --out as
<name>.tex for \\input in the paper or its supplementary material. Every
number is read from the results files, except in the tables of the failure
conditions and of the curriculum: these are computed from the study settings
(sensordrop.config, sensordrop.curriculum, sensordrop.outages) and, for the
share of the natural outages, from design.json (sensordrop.design). A table
whose inputs are absent from the results is not written; tables.json lists the
tables written and skipped.

Tables:
  conditions                failure conditions and the share of history cells selected for removal
  curriculum                probability that a training minibatch receives each condition
  mae_<network>             MAE per condition and model, mean and SD over seeds
  rmse_<network>            RMSE per condition and model, mean and SD over seeds
  confirmatory_<network>    baseline minus FAR-GF-RC with 95% interval and Holm p
  differences_<network>     every model minus FAR-GF-RC, all passes, uncorrected
  variability_<network>     spread of the differences over mask draws, variance components
  groups_<network>          MAE and RMSE of failed, boundary and other sensors under TT and GC
  availability_<network>    MAE by sensor availability, clean history and outages
  horizon_<network>         MAE 15, 30 and 60 minutes ahead
  metrics_<network>         RMSE, MAPE and WMAPE per condition
  checkpoint_<network>      sensitivity to the checkpoint-selection rule
  recommendation            the recommendation rule per network and failure family
  ablation                  variant minus FAR-GF-RC per failure family, with intervals
  ablation_conditions       variant minus FAR-GF-RC per condition
  held_out                  withheld failure conditions against the main FAR-GF-RC
  efficiency                parameters, time and memory on the full network
  training                  training budget, continuation and wall time per model
  scale                     predicted scale of FAR-GF-RC against its errors (sensordrop.uncertainty)
  reliability_history       reliability scores by availability and elapsed gap
  reliability_latest        errors and predicted scale by the availability of the latest value

Usage: python -m sensordrop.tables --results <results folder> --out <tables folder>
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from . import budget, config, curriculum, outages
from .results import CONFIRMATORY, FAILURE_FAMILIES, REFERENCE, pass_order

MODEL_ORDER = ("far-gf-rc", "graph-wavenet", "fill-gwn", "dcrnn", "ms-gru")
MODEL_LABELS = {"far-gf-rc": "FAR-GF-RC", "graph-wavenet": "Graph WaveNet",
                "fill-gwn": "Causal fill + Graph WaveNet", "dcrnn": "DCRNN", "ms-gru": "MS-GRU"}
HEADER_LABELS = {"fill-gwn": r"\makecell{Causal fill +\\Graph WaveNet}"}
NARROW_LABELS = {"fill-gwn": r"\makecell[l]{Causal fill +\\Graph WaveNet}"}
NETWORK_LABELS = {"pems-bay": "PEMS-BAY", "metr-la": "METR-LA"}
VARIANT_ORDER = ("no-physical", "no-adaptive", "gate-one", "gate-mask", "no-failure-inputs", "no-reconstruction",
                 "no-heteroscedastic", "uniform-mixed", "fixed-middle")
VARIANT_LABELS = {
    "no-physical": "Without physical graph",
    "no-adaptive": "Without adaptive graph",
    "gate-one": "Reliability fixed at one",
    "gate-mask": "Reliability equal to the mask",
    "no-failure-inputs": "Without availability and gap channels",
    "no-reconstruction": "Without reconstruction term",
    "no-heteroscedastic": "Without likelihood term",
    "uniform-mixed": "Uniform mixed training",
    "fixed-middle": "Fixed-severity training",
}
HELD_OUT_ORDER = ("exclude-tt", "exclude-gc", "lowest-only")
HELD_OUT_LABELS = {"exclude-tt": "Without TT", "exclude-gc": "Without GC", "lowest-only": "Lowest severities"}
HELD_OUT_HEADINGS = {"exclude-tt": "Trained without TT failures", "exclude-gc": "Trained without GC failures",
                     "lowest-only": "Trained on the lowest severity of each family"}
FAMILY_LABELS = {"clean": "Clean", "iid": "IID", "tt": "TT", "gc": "GC"}
HORIZONS = ((3, 15), (6, 30), (12, 60))
WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine",
         10: "ten", 20: "twenty", 30: "thirty"}


# ---------------------------------------------------------------------- reading and formatting
def read(path: Path) -> list[dict]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def num(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def words(n: int) -> str:
    return WORDS.get(n, str(n))


def counted(values) -> str:
    """One count in words, or the range of several."""
    values = sorted({int(v) for v in values})
    if not values:
        return "no"
    return words(values[0]) if len(values) == 1 else f"{values[0]} to {values[-1]}"


def fixed(x: float, digits: int) -> str:
    text = f"{x:.{digits}f}"
    if text.startswith("-") and float(text) == 0.0:
        text = text[1:]
    return text


def value(x: float, digits: int) -> str:
    return "n/a" if math.isnan(x) else f"${fixed(x, digits)}$"


def mean_sd(mean: float, sd: float, digits: int, underline: bool = False) -> str:
    if math.isnan(mean):
        return "n/a"
    text = fixed(mean, digits)
    if underline:
        text = rf"\underline{{{text}}}"
    if not math.isnan(sd):
        text += rf"\pm{fixed(sd, digits)}"
    return f"${text}$"


def with_interval(mean: float, low: float, high: float, digits: int) -> str:
    if math.isnan(mean):
        return "n/a"
    if math.isnan(low) or math.isnan(high):
        return f"${fixed(mean, digits)}$"
    return rf"${fixed(mean, digits)}$ $[{fixed(low, digits)},\,{fixed(high, digits)}]$"


def interval(low: float, high: float, digits: int) -> str:
    if math.isnan(low) or math.isnan(high):
        return "n/a"
    return rf"$[{fixed(low, digits)},\,{fixed(high, digits)}]$"


def p_value(p: float) -> str:
    if math.isnan(p):
        return "n/a"
    return "$<0.001$" if p < 0.001 else f"${p:.3f}$"


def integer(x: float) -> str:
    return "n/a" if math.isnan(x) else f"{int(round(x)):,}"


def spread(values, digits: int = 0) -> str:
    """The value, or the range of several, of a list of numbers."""
    values = sorted(v for v in values if not math.isnan(v))
    if not values:
        return "n/a"
    low, high = fixed(values[0], digits), fixed(values[-1], digits)
    return low if low == high else f"{low}--{high}"


def header_label(model: str) -> str:
    return HEADER_LABELS.get(model, MODEL_LABELS.get(model, model))


def sd_over(values) -> float:
    values = [v for v in values if not math.isnan(v)]
    return statistics.stdev(values) if len(values) >= 2 else math.nan


def mean_over(values) -> float:
    values = [v for v in values if not math.isnan(v)]
    return statistics.fmean(values) if values else math.nan


# ---------------------------------------------------------------------- table assembly
@dataclass
class Table:
    """One LaTeX table: column specification, header lines, body rows and a note under the table."""

    name: str
    caption: str
    label: str
    columns: str
    header: list[str]
    body: list = field(default_factory=list)
    note: str = ""
    wide: bool = True
    tabcolsep: int = 4
    narrow_signs: bool = False  # less space around the plus-minus signs, for tables with many columns

    def width(self) -> int:
        return sum(1 for c in self.columns if c in "lcr")

    def check(self) -> None:
        for row in self.body:
            if isinstance(row, list) and len(row) != self.width():
                raise ValueError(f"table {self.name}: row {row[:2]} has {len(row)} cells, expected {self.width()}")

    def render(self) -> str:
        self.check()
        env, width = ("table*", r"\textwidth") if self.wide else ("table", r"\columnwidth")
        lines = [rf"\begin{{{env}}}[!t]", rf"\caption{{{self.caption}}}", rf"\label{{{self.label}}}",
                 r"\centering", r"\begingroup", r"\footnotesize", rf"\setlength{{\tabcolsep}}{{{self.tabcolsep}pt}}"
                 + (r"\medmuskip=1mu\relax" if self.narrow_signs else ""),
                 r"\renewcommand{\arraystretch}{1.10}",
                 rf"\begin{{tabular*}}{{{width}}}{{@{{\extracolsep{{\fill}}}}{self.columns}@{{}}}}", r"\toprule"]
        for line in self.header:
            lines.append(line if line.startswith("\\cmidrule") else line + r" \\")
        lines.append(r"\midrule")
        for row in self.body:
            lines.append(row if isinstance(row, str) else " & ".join(row) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular*}"]
        if self.note:
            lines += [r"\par\vspace{1mm}", rf"\noindent\begin{{minipage}}{{{width}}}", r"\footnotesize", r"\RaggedRight",
                      self.note, r"\end{minipage}"]
        lines += [r"\endgroup", rf"\end{{{env}}}", ""]
        return "\n".join(lines)


def grouped(body: list, family: str, previous: list) -> None:
    """Adds vertical space between groups of rows."""
    if previous and previous[0] != family:
        body.append(r"\addlinespace")
    previous[:] = [family]


# ---------------------------------------------------------------------- results
class Data:
    """The results files of sensordrop.results, indexed."""

    def __init__(self, folder: Path):
        folder = Path(folder)
        self.summary = read(folder / "summary.csv")
        self.seed_rows = read(folder / "seed_metrics.csv")
        self.metrics = read(folder / "metrics.csv")
        self.comparisons = read(folder / "comparisons.csv")
        self.recommendation = read(folder / "recommendation.csv")
        self.held_out = read(folder / "held_out.csv")
        self.training = read(folder / "training.csv")
        self.efficiency = read(folder / "efficiency.csv")
        self.design = (json.loads((folder / "design.json").read_text()) if (folder / "design.json").exists()
                       else None)
        self.status = json.loads((folder / "status.json").read_text())
        extra = folder / "uncertainty"
        self.uncertainty = read(extra / "summary.csv")
        self.uncertainty_passes = read(extra / "passes.csv")
        self.history_reliability = read(extra / "history_reliability.csv")
        self.latest_reliability = read(extra / "latest_reliability.csv")
        self.scale_bins = read(extra / "scale_bins.csv")
        self.uncertainty_status = (json.loads((extra / "status.json").read_text())
                                   if (extra / "status.json").exists() else {})
        self.trace_file = extra / "trace.npz"
        self.main = {(r["network"], r["run"], r["checkpoint"], r["pass"]): r for r in self.summary
                     if r["role"] == "main"}

    def models(self, network: str, checkpoint: str = "best") -> list[str]:
        present = {run for (net, run, cp, _) in self.main if net == network and cp == checkpoint}
        return [m for m in MODEL_ORDER if m in present]

    def counts(self, network: str, families: tuple[str, ...], column: str = "draws") -> set:
        return {r[column] for r in self.summary if r["network"] == network and r["role"] == "main"
                and r["family"] in families}

    def compared(self, network: str, kinds: tuple[str, ...], checkpoints=("best", "best")) -> dict:
        return {(r["other"], r["pass"]): r for r in self.comparisons
                if r["network"] == network and r["kind"] in kinds and r["reference"] == REFERENCE
                and (r["reference_checkpoint"], r["other_checkpoint"]) == checkpoints}


def seeds_phrase(data: Data, network: str) -> str:
    seeds = data.counts(network, ("clean",), "seeds")
    return f"{counted(seeds)} training seed" + ("" if seeds == {"1"} else "s")


# ---------------------------------------------------------------------- tables per network
def _overall_table(data: Data, network: str, metric: str) -> Table | None:
    """MAE or RMSE of every model per condition, mean and SD over seeds, lowest mean underlined."""
    models = data.models(network)
    if REFERENCE not in models:
        return None
    net = NETWORK_LABELS[network]
    name = metric.upper()
    wide = len(models) > 3
    table = Table(f"{metric}_{network}", f"Overall {name} (mph) on {net} Under Clean History, Nine Failure "
                  "Conditions and Three Persistent-Outage Levels", f"tab:{metric}_{network}",
                  "l" + "c" * len(models), ["Condition & " + " & ".join(header_label(m) for m in models)],
                  wide=wide, tabcolsep=4 if wide else 3)
    previous: list = []
    for key, label, family in pass_order(network):
        grouped(table.body, family, previous)
        means = {m: num(data.main[(network, m, "best", key)][f"{metric}_mean"]) for m in models
                 if (network, m, "best", key) in data.main}
        lowest = min(means.values()) if means else math.nan
        cells = [label]
        for m in models:
            r = data.main.get((network, m, "best", key))
            cells.append(mean_sd(num(r[f"{metric}_mean"]), num(r[f"{metric}_sd"]), 3, means[m] == lowest)
                         if r else "n/a")
        table.body.append(cells)
    draws = counted(data.counts(network, FAILURE_FAMILIES))
    outage_draws = counted(data.counts(network, ("persistent",)))
    statistic = ("Mean $\\pm$ sample standard deviation over " if data.counts(network, ("clean",), "seeds") != {"1"}
                 else "Value for ")
    table.note = (f"{statistic}{seeds_phrase(data, network)} of the {name} over all natively available target cells, "
                  f"averaged over {draws} mask draws per failure condition and {outage_draws} per "
                  "persistent-outage level; clean history is evaluated once. The lowest mean in each row is "
                  "underlined.")
    return table


def mae_table(data: Data, network: str) -> Table | None:
    return _overall_table(data, network, "mae")


def rmse_table(data: Data, network: str) -> Table | None:
    return _overall_table(data, network, "rmse")


def confirmatory_table(data: Data, network: str) -> Table | None:
    rows = data.compared(network, ("confirmatory",))
    baselines = [b for b in CONFIRMATORY[network] if any(o == b for o, _ in rows)]
    if not baselines:
        return None
    net = NETWORK_LABELS[network]
    n = 3 * len(baselines)
    header = [" & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{MODEL_LABELS[b]}}}" for b in baselines),
              " ".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(baselines))),
              "Condition & " + " & ".join(["Difference", r"95\% interval", "Holm $p$"] * len(baselines))]
    compared = MODEL_LABELS[baselines[0]] if len(baselines) == 1 else "Each Graph Baseline"
    table = Table(f"confirmatory_{network}", f"Paired Differences in MAE (mph) Between {compared} and "
                  f"FAR-GF-RC on {net}", f"tab:confirmatory_{network}", "l" + "c" * n, header,
                  wide=len(baselines) > 1, tabcolsep=3)
    previous: list = []
    for key, label, family in pass_order(network):
        if family == "persistent":
            continue
        grouped(table.body, family, previous)
        cells = [label]
        for b in baselines:
            r = rows.get((b, key))
            cells += ([value(num(r["mean"]), 3), interval(num(r["low"]), num(r["high"]), 3), p_value(num(r["p_holm"]))]
                      if r else ["n/a"] * 3)
        table.body.append(cells)
    sizes = {r["holm_size"] for r in rows.values()}
    dfs = {fixed(num(r["df"]), 0) for r in rows.values() if not math.isnan(num(r["df"]))}
    table.note = (f"Difference is the MAE of the baseline minus that of FAR-GF-RC in mph, averaged over "
                  f"{seeds_phrase(data, network)} and {counted(data.counts(network, FAILURE_FAMILIES))} mask draws "
                  "per condition; positive values favor FAR-GF-RC. The 95\\% interval and the test come from the "
                  "crossed seed-by-draw analysis"
                  + (f" with {counted(dfs)} degrees of freedom" if dfs else "")
                  + " (for clean history, evaluated once, the paired $t$-test over seeds). Holm $p$ is adjusted "
                  f"over the {counted(sizes)} comparisons of the confirmatory family on {net}.")
    return table


def differences_table(data: Data, network: str) -> Table | None:
    rows = data.compared(network, ("confirmatory", "descriptive", "persistent"))
    models = [m for m in data.models(network) if m != REFERENCE and any(o == m for o, _ in rows)]
    if not models:
        return None
    net = NETWORK_LABELS[network]
    table = Table(f"differences_{network}", f"Paired Differences in MAE (mph) Between Each Model and FAR-GF-RC on "
                  f"{net}, Without Multiplicity Correction", f"tab:differences_{network}", "l" + "c" * len(models),
                  ["Condition & " + " & ".join(header_label(m) for m in models)], tabcolsep=3)
    previous: list = []
    for key, label, family in pass_order(network):
        grouped(table.body, family, previous)
        cells = [label]
        for m in models:
            r = rows.get((m, key))
            cells.append(with_interval(num(r["mean"]), num(r["low"]), num(r["high"]), 3) if r else "n/a")
        table.body.append(cells)
    table.note = ("Each entry is the MAE of the model minus that of FAR-GF-RC in mph with its 95\\% interval from "
                  "the crossed seed-by-draw analysis (for clean history, evaluated once, over the seeds only); "
                  "positive values favor FAR-GF-RC. The intervals are not "
                  "corrected for multiplicity; the confirmatory tests of the graph baselines are reported with "
                  "Holm correction separately.")
    return table


def variability_table(data: Data, network: str) -> Table | None:
    rows = data.compared(network, ("confirmatory",))
    baselines = [b for b in CONFIRMATORY[network] if any(o == b for o, _ in rows)]
    if not baselines:
        return None
    net = NETWORK_LABELS[network]
    header = [r" & & \multicolumn{3}{c}{Difference over draws (mph)} & & "
              r"\multicolumn{3}{c}{Standard deviation (mph)}",
              r"\cmidrule(lr){3-5} \cmidrule(lr){7-9}",
              r"Baseline & Condition & Smallest & Median & Largest & \makecell{FAR-GF-RC lower\\(\% of draws)} & "
              r"Seed & Draw & Residual"]
    table = Table(f"variability_{network}", f"Variation of the Confirmatory Differences Over Mask Draws and "
                  f"Training Seeds on {net}", f"tab:variability_{network}", "ll" + "c" * 7, header, tabcolsep=3)
    for b in baselines:
        if table.body:
            table.body.append(r"\addlinespace")
        first = True
        for key, label, family in pass_order(network):
            if family == "persistent" or (b, key) not in rows:
                continue
            r = rows[(b, key)]
            components = [math.sqrt(num(r[c])) if num(r[c]) >= 0 else math.nan
                          for c in ("var_seed", "var_draw", "var_residual")]
            table.body.append([MODEL_LABELS[b] if first else "", label, value(num(r["draw_min"]), 3),
                               value(num(r["draw_median"]), 3), value(num(r["draw_max"]), 3),
                               value(100.0 * num(r["share_reference_better"]), 0)]
                              + [value(c, 4) for c in components])
            first = False
    table.note = ("For each mask draw the difference (baseline minus FAR-GF-RC, mph) is averaged over the training "
                  "seeds; the smallest, median and largest of these per-draw differences are shown with the share "
                  "of draws in which FAR-GF-RC has the lower MAE. The last three columns are the square roots of "
                  "the seed, draw and residual variance components of the crossed analysis, truncated at zero. "
                  "Clean history has one evaluation, so its draw and residual components are not defined.")
    return table


def groups_table(data: Data, network: str) -> Table | None:
    seed = defaultdict(dict)
    for r in data.seed_rows:
        if r["network"] == network and r["role"] == "main" and r["checkpoint"] == "best":
            seed[(r["run"], r["pass"])][r["seed"]] = r
    models = data.models(network)
    if REFERENCE not in models:
        return None
    net = NETWORK_LABELS[network]
    header = [r" & & \multicolumn{3}{c}{MAE (mph)} & \multicolumn{3}{c}{RMSE (mph)} & ",
              r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
              r"Condition & Model & Failed & Boundary & \makecell{Unaffected or\\operational} & "
              r"Failed & Boundary & \makecell{Unaffected or\\operational} & "
              r"\makecell{Failed, MAE\\increase over\\clean (\%)}"]
    table = Table(f"groups_{network}", f"MAE and RMSE (mph) by Sensor Group Under Temporal-Tail and Geographic-Cluster "
                  f"Failure on {net}", f"tab:groups_{network}", "llccccccc", header, tabcolsep=2,
                  narrow_signs=True)
    for key, label, family in pass_order(network):
        if family not in ("tt", "gc"):
            continue
        if table.body:
            table.body.append(r"\addlinespace")
        for i, m in enumerate(models):
            per_seed = seed.get((m, key), {})
            clean = seed.get((m, "clean"), {})
            cells = [label if i == 0 else "", MODEL_LABELS[m]]
            for metric in ("mae", "rmse"):
                for g in (0, 1, 2):
                    if family == "tt" and g == 1:
                        cells.append("")
                        continue
                    values = [num(r[f"{metric}_group{g}"]) for r in per_seed.values()]
                    cells.append(mean_sd(mean_over(values), sd_over(values), 3))
            increase = [100.0 * (num(per_seed[s]["mae_group0"]) / num(clean[s]["mae"]) - 1.0)
                        for s in per_seed if s in clean]
            cells.append(mean_sd(mean_over(increase), sd_over(increase), 1))
            table.body.append(cells)
    table.note = ("Under GC failure, boundary sensors are the sensors that did not fail among the four nearest "
                  "physical neighbors of a failed sensor and the rest are unaffected; under TT failure the sensors "
                  "that did not fail are operational and there is no boundary group. The increase is that of the "
                  "failed sensors' MAE over the model's overall MAE under clean history, computed per seed. "
                  "Mean $\\pm$ sample standard deviation over seeds.")
    return table


def availability_table(data: Data, network: str) -> Table | None:
    models = data.models(network)
    if REFERENCE not in models:
        return None
    share = defaultdict(list)
    for r in data.metrics:
        if r["network"] == network and r["run"] == REFERENCE and r["checkpoint"] == "best":
            cells = num(r["cells"])
            if cells > 0:
                share[r["pass"]].append(100.0 * num(r["cells_group0"]) / cells)
    net = NETWORK_LABELS[network]
    header = [r" & & & \multicolumn{3}{c}{MAE by latest availability (mph)}",
              r"\cmidrule(lr){4-6}",
              r"History & \makecell{Target cells\\currently out (\%)} & Model & Currently out & Recently out & "
              r"Fully observed"]
    table = Table(f"availability_{network}", f"MAE (mph) by Sensor Availability Under Clean History and "
                  f"Persistent Outages on {net}", f"tab:availability_{network}", "lclccc", header, tabcolsep=3)
    for key, label, family in pass_order(network):
        if family not in ("clean", "persistent"):
            continue
        if table.body:
            table.body.append(r"\addlinespace")
        for i, m in enumerate(models):
            r = data.main.get((network, m, "best", key))
            cells = [label if i == 0 else "", value(mean_over(share[key]), 2) if i == 0 else "", MODEL_LABELS[m]]
            cells += [mean_sd(num(r[f"mae_group{g}_mean"]), num(r[f"mae_group{g}_sd"]), 3) if r else "n/a"
                      for g in (0, 1, 2)]
            table.body.append(cells)
    table.note = ("A sensor is currently out in a window if its latest history value is unavailable, recently out if "
                  "an earlier history value is unavailable but the latest is available, and fully observed "
                  "otherwise. The second column gives the share of evaluated target cells whose sensor is currently "
                  "out. Mean $\\pm$ sample standard deviation over seeds"
                  + ("; n/a marks a group without cells." if any(isinstance(row, list) and "n/a" in row
                                                                for row in table.body) else "."))
    return table


def horizon_table(data: Data, network: str) -> Table | None:
    models = data.models(network)
    if REFERENCE not in models:
        return None
    net = NETWORK_LABELS[network]
    order = pass_order(network)
    chosen = [order[0]] + [[o for o in order if o[2] == fam][-1] for fam in FAILURE_FAMILIES]
    header = [r" & & \multicolumn{3}{c}{MAE at forecast horizon (mph)}", r"\cmidrule(lr){3-5}",
              "Condition & Model & " + " & ".join(f"{minutes} min" for _, minutes in HORIZONS)]
    table = Table(f"horizon_{network}", f"MAE (mph) 15, 30 and 60 Minutes Ahead on {net}",
                  f"tab:horizon_{network}", "llccc", header, wide=False, tabcolsep=2)
    for key, label, _ in chosen:
        if table.body:
            table.body.append(r"\addlinespace")
        for i, m in enumerate(models):
            r = data.main.get((network, m, "best", key))
            cells = [label if i == 0 else "", NARROW_LABELS.get(m, MODEL_LABELS[m])]
            cells += [mean_sd(num(r[f"mae_lead{lead}_mean"]), num(r[f"mae_lead{lead}_sd"]), 3) if r else "n/a"
                      for lead, _ in HORIZONS]
            table.body.append(cells)
    table.note = ("MAE of the forecasts 3, 6 and 12 steps of five minutes ahead, for clean history and the most "
                  "severe condition of each failure family. Mean $\\pm$ sample standard deviation over seeds.")
    return table


def metrics_table(data: Data, network: str) -> Table | None:
    models = data.models(network)
    if REFERENCE not in models:
        return None
    net = NETWORK_LABELS[network]
    conditions = [(k, lab) for k, lab, fam in pass_order(network) if fam != "persistent"]
    table = Table(f"metrics_{network}", f"RMSE (mph), MAPE (\\%) and WMAPE (\\%) on {net}",
                  f"tab:metrics_{network}", "l" + "c" * len(conditions),
                  ["Model & " + " & ".join(lab for _, lab in conditions)], tabcolsep=3)
    for metric, title, digits in (("rmse", "RMSE (mph)", 3), ("mape", "MAPE (\\%)", 2), ("wmape", "WMAPE (\\%)", 2)):
        if table.body:
            table.body.append(r"\addlinespace")
        table.body.append(rf"\multicolumn{{{len(conditions) + 1}}}{{l}}{{{title}}} \\")
        for m in models:
            cells = [MODEL_LABELS[m]]
            for k, _ in conditions:
                r = data.main.get((network, m, "best", k))
                cells.append(value(num(r[f"{metric}_mean"]), digits) if r else "n/a")
            table.body.append(cells)
    table.note = ("Means over seeds of the root mean square error, the mean absolute percentage error and the "
                  "weighted mean absolute percentage error (absolute errors summed over cells divided by the summed "
                  "true speeds), all over natively available target cells.")
    return table


def checkpoint_table(data: Data, network: str) -> Table | None:
    alt_models = data.models(network, "best_alt")
    if REFERENCE not in alt_models:
        return None
    others = [m for m in alt_models if m != REFERENCE]
    rows = {}
    for r in data.comparisons:
        if r["network"] == network and r["kind"] in ("checkpoint", "confirmatory", "descriptive"):
            rows[(r["reference"], r["reference_checkpoint"], r["other"], r["other_checkpoint"], r["pass"])] = r
    net = NETWORK_LABELS[network]
    header = [r" & \multicolumn{" + str(1 + len(others)) + r"}{c}{Alternative minus main rule (mph)} & "
              + " & ".join(rf"\multicolumn{{2}}{{c}}{{{MODEL_LABELS[m]} minus FAR-GF-RC (mph)}}" for m in others),
              rf"\cmidrule(lr){{2-{2 + len(others)}}} "
              + " ".join(rf"\cmidrule(lr){{{3 + len(others) + 2 * i}-{4 + len(others) + 2 * i}}}"
                         for i in range(len(others))),
              "Condition & " + " & ".join(MODEL_LABELS[m] for m in alt_models) + " & "
              + " & ".join(["Main rule", "Alternative rule"] * len(others))]
    table = Table(f"checkpoint_{network}", f"Sensitivity of the MAE (mph) to the Checkpoint-Selection Rule on {net}",
                  f"tab:checkpoint_{network}", "l" + "c" * (len(alt_models) + 2 * len(others)), header, tabcolsep=3)
    previous: list = []
    for key, label, family in pass_order(network):
        if family == "persistent":
            continue
        grouped(table.body, family, previous)
        cells = [label]
        for m in alt_models:
            r = rows.get((m, "best", m, "best_alt", key))
            cells.append(with_interval(num(r["mean"]), num(r["low"]), num(r["high"]), 3) if r else "n/a")
        for m in others:
            main = rows.get((REFERENCE, "best", m, "best", key))
            alt = rows.get((REFERENCE, "best_alt", m, "best_alt", key))
            cells.append(value(num(main["mean"]), 3) if main else "n/a")
            cells.append(with_interval(num(alt["mean"]), num(alt["low"]), num(alt["high"]), 3) if alt else "n/a")
        table.body.append(cells)
    compared_text = MODEL_LABELS[others[0]] if len(others) == 1 else "each baseline"
    table.note = ("The main rule keeps the checkpoint with the lowest selection MAE on the selection composite of "
                  "failure conditions; the alternative rule adds the same windows with clean history. The first "
                  "columns give the change in MAE when the alternative checkpoint replaces the main one; the last "
                  f"columns compare {compared_text} with FAR-GF-RC when both use the same rule. 95\\% intervals "
                  "from the crossed seed-by-draw analysis (for clean history, evaluated once, over the seeds "
                  "only), without multiplicity correction.")
    return table


# ---------------------------------------------------------------------- tables over networks
def recommendation_table(data: Data) -> Table | None:
    if not data.recommendation:
        return None
    labels = {"recommended": "Recommended",
              "lowest mean MAE in every condition, not established in all": "Lowest, not established",
              "not the lowest mean MAE in every condition": "Not lowest in every condition"}
    header = [r"Network & Failure family & \makecell{Lowest family-\\average MAE} & "
              r"\makecell{FAR-GF-RC lowest\\in every condition} & \makecell{Conditions\\established} & Outcome"]
    table = Table("recommendation", "Recommendation Rule per Network and Failure Family", "tab:recommendation",
                  "llcccl", header, tabcolsep=3)
    previous: list = []
    for r in data.recommendation:
        grouped(table.body, r["network"], previous)
        established = [c for c in r["conditions_established"].split(";") if c]
        total = len(r["lowest_per_condition"].split(";"))
        table.body.append([NETWORK_LABELS[r["network"]], FAMILY_LABELS[r["family"]],
                           MODEL_LABELS.get(r["lowest_family_average"], r["lowest_family_average"]),
                           "Yes" if r["far_lowest_in_every_condition"] == "True" else "No",
                           f"{len(established)} of {total}", labels.get(r["outcome"], r["outcome"])])
    table.note = ("FAR-GF-RC is recommended for a failure family when its mean MAE is the lowest of all models in "
                  "every condition of the family and its advantage over every confirmatory graph baseline is "
                  "significant after Holm correction in every condition. Conditions established counts the "
                  "conditions in which that holds.")
    return table


def ablation_table(data: Data) -> Table | None:
    rows = {(r["other"], r["pass"]): r for r in data.comparisons if r["kind"] == "ablation"}
    variants = [v for v in VARIANT_ORDER if any(o.endswith(f"__{v}") for o, _ in rows)]
    if not variants:
        return None
    network = next(r["network"] for r in data.comparisons if r["kind"] == "ablation")
    families = ("clean",) + FAILURE_FAMILIES
    header = [r" & \multicolumn{4}{c}{Variant minus FAR-GF-RC, averaged over the conditions of the family (mph)}",
              r"\cmidrule(lr){2-5}",
              "Variant & " + " & ".join(FAMILY_LABELS[f] for f in families)]
    table = Table("ablation", f"Ablations of FAR-GF-RC on {NETWORK_LABELS[network]}, MAE Differences (mph) per "
                  "Failure Family", "tab:ablation", "lcccc", header, tabcolsep=3)
    first = next(iter(rows.values()))
    reference = [rows.get((first["other"], f"family-{f}")) for f in families]
    table.body.append(["FAR-GF-RC, MAE"] + [value(num(r["mae_reference"]), 3) if r else "n/a" for r in reference])
    table.body.append(r"\addlinespace")
    for v in variants:
        run = f"{REFERENCE}__{v}"
        cells = [VARIANT_LABELS[v]]
        for f in families:
            r = rows.get((run, f"family-{f}"))
            cells.append(with_interval(num(r["mean"]), num(r["low"]), num(r["high"]), 3) if r else "n/a")
        table.body.append(cells)
    table.note = ("The first row gives the MAE of FAR-GF-RC averaged over the conditions of each family. Each other "
                  "entry is the MAE of the variant minus that of FAR-GF-RC with the same training seeds and mask "
                  "draws, averaged over the conditions of the family; positive values mean that the variant is less "
                  "accurate. 95\\% intervals from the crossed seed-by-draw analysis (for clean history, "
                  "evaluated once, over the seeds only), without multiplicity correction.")
    return table


def ablation_conditions_table(data: Data) -> Table | None:
    rows = {(r["other"], r["pass"]): r for r in data.comparisons if r["kind"] == "ablation"}
    variants = [v for v in VARIANT_ORDER if any(o.endswith(f"__{v}") for o, _ in rows)]
    if not variants:
        return None
    network = next(r["network"] for r in data.comparisons if r["kind"] == "ablation")
    conditions = [(k, lab) for k, lab, fam in pass_order(network) if fam != "persistent"]
    table = Table("ablation_conditions", f"Ablations of FAR-GF-RC on {NETWORK_LABELS[network]}, MAE Differences "
                  "(mph) per Condition", "tab:ablation_conditions", "l" + "c" * len(conditions),
                  ["Variant & " + " & ".join(lab for _, lab in conditions)], tabcolsep=2)
    for v in variants:
        run = f"{REFERENCE}__{v}"
        cells = [VARIANT_LABELS[v]]
        for k, _ in conditions:
            r = rows.get((run, k))
            if r is None:
                cells.append("n/a")
                continue
            excludes = num(r["low"]) > 0 or num(r["high"]) < 0
            cells.append(value(num(r["mean"]), 3) + ("$^{*}$" if excludes else ""))
        table.body.append(cells)
    table.note = ("MAE of the variant minus that of FAR-GF-RC with the same training seeds and mask draws, in mph; "
                  "positive values mean that the variant is less accurate. An asterisk marks a 95\\% interval of "
                  "the crossed seed-by-draw analysis (for clean history, over the seeds only) that excludes zero, "
                  "without multiplicity correction.")
    return table


def held_out_table(data: Data) -> Table | None:
    if not data.held_out:
        return None
    compared = {(r["other"], r["pass"]): r for r in data.comparisons if r["kind"] == "held-out"}
    if compared:
        return held_out_seeds_table(data, compared)
    by_variant = defaultdict(list)
    for r in data.held_out:
        by_variant[r["variant"]].append(r)
    seeds = sorted({r["seed"] for r in data.held_out})
    header = [r"Training & Condition & \makecell{Withheld-\\condition\\run} & \makecell{FAR-GF-RC,\\all conditions} & "
              r"Difference & \makecell{Relative\\(\%)}"]
    table = Table("held_out", "MAE (mph) Under Failure Conditions Withheld From Training", "tab:held_out", "llcccc",
                  header, wide=False, tabcolsep=2)
    for v in HELD_OUT_ORDER:
        if v not in by_variant:
            continue
        if table.body:
            table.body.append(r"\addlinespace")
        rows = by_variant[v]
        first = True
        for r in rows:
            if r["held_out"] != "True":
                continue
            table.body.append([HELD_OUT_LABELS[v] if first else "", r["label"], value(num(r["mae_variant"]), 3),
                               value(num(r["mae_main"]), 3), value(num(r["difference"]), 3),
                               value(num(r["relative_percent"]), 1)])
            first = False
        seen = [r for r in rows if r["held_out"] != "True" and r["family"] != "clean"]
        if seen:
            table.body.append(["", "Trained, mean", value(mean_over(num(r["mae_variant"]) for r in seen), 3),
                               value(mean_over(num(r["mae_main"]) for r in seen), 3),
                               value(mean_over(num(r["difference"]) for r in seen), 3),
                               value(mean_over(num(r["relative_percent"]) for r in seen), 1)])
    table.note = (f"Training seed {', '.join(seeds)}. Each withheld-condition run is FAR-GF-RC trained without the named "
                  "conditions (TT failure, GC failure, or every severity above the lowest of each family) and "
                  "compared with the FAR-GF-RC of the main comparison with the same seed on the same mask draws. "
                  "Difference is the withheld-condition run minus the main run; the last row of each group averages the "
                  "failure conditions that remained in training.")
    return table


def held_out_seeds_table(data: Data, compared: dict) -> Table:
    """Withheld-condition runs with the seeds of the main comparison: means over seeds and draws, crossed 95% intervals."""
    seeds = sorted({int(r["seed"]) for r in data.held_out})
    draws = sorted({int(r["draws"]) for r in data.held_out if r["family"] != "clean"})
    header = [r"Condition & \makecell{Withheld-\\condition\\run} & \makecell{FAR-GF-RC,\\all conditions} & "
              r"\makecell{Difference\\(95\% interval)} & \makecell{Relative\\(\%)}"]
    table = Table("held_out", "MAE (mph) Under Failure Conditions Withheld From Training on PEMS-BAY", "tab:held_out",
                  "lcccc", header, wide=False, tabcolsep=2)
    by_variant = defaultdict(dict)
    for r in data.held_out:
        by_variant[r["variant"]][r["pass"]] = (r["label"], r["family"], r["held_out"] == "True")
    for v in HELD_OUT_ORDER:
        if v not in by_variant:
            continue
        run = f"{REFERENCE}__{v}"
        if table.body:
            table.body.append(r"\addlinespace")
        table.body.append(rf"\multicolumn{{5}}{{@{{}}l}}{{{HELD_OUT_HEADINGS[v]}}} \\")
        trained = []
        for key, (label, family, held) in by_variant[v].items():
            r = compared.get((run, key))
            if r is None:
                continue
            if not held:
                if family != "clean":
                    trained.append(r)
                continue
            table.body.append([label, value(num(r["mae_other"]), 3), value(num(r["mae_reference"]), 3),
                               with_interval(num(r["mean"]), num(r["low"]), num(r["high"]), 3),
                               value(num(r["relative_percent"]), 1)])
        if trained:
            table.body.append(["Trained, mean", value(mean_over(num(r["mae_other"]) for r in trained), 3),
                               value(mean_over(num(r["mae_reference"]) for r in trained), 3),
                               value(mean_over(num(r["mean"]) for r in trained), 3),
                               value(mean_over(num(r["relative_percent"]) for r in trained), 1)])
    seed_text = (", ".join(str(x) for x in seeds[:-1]) + f" and {seeds[-1]}") if len(seeds) > 1 else str(seeds[0])
    draw_text = words(draws[0]) if len(draws) == 1 else "the"
    table.note = (f"Mean over training seeds {seed_text}, each averaged over {draw_text} mask draws. Each group "
                  "compares FAR-GF-RC trained under the schedule named in its heading with the FAR-GF-RC "
                  "of the main comparison, trained on all conditions, for the same seeds and mask draws. Difference "
                  "is the withheld-condition run minus the main run, with the 95\\% interval of the crossed seed-by-draw "
                  "analysis, without multiplicity correction. The last row of each group averages the failure "
                  "conditions that remained in training.")
    return table


def efficiency_table(data: Data) -> Table | None:
    if not data.efficiency:
        return None
    full = max(int(r["sensors"]) for r in data.efficiency)
    rows = {r["model"]: r for r in data.efficiency if int(r["sensors"]) == full}
    models = [m for m in MODEL_ORDER if m in rows]
    header = [r"Model & Parameters & \makecell{Estimated training\\time per epoch (min)} & \makecell{Inference,\\32 windows (ms)} & "
              r"\makecell{Inference,\\one window (ms)} & \makecell{Peak memory,\\training (MiB)} & "
              r"\makecell{Peak memory,\\inference (MiB)}"]
    table = Table("efficiency", f"Parameters, Time and GPU Memory on the Full Network of {full} Sensors",
                  "tab:efficiency", "lcccccc", header, tabcolsep=3)
    def timed(r: dict, column: str, digits: int) -> str:
        """Median over the rounds, followed by the range over the rounds when it was recorded."""
        median = value(num(r[column]), digits)
        if r.get(f"{column}_min") in (None, "") or r.get(f"{column}_max") in (None, ""):
            return median
        return f"{median} ({value(num(r[column + '_min']), digits)}--{value(num(r[column + '_max']), digits)})"

    for m in models:
        r = rows[m]
        table.body.append([MODEL_LABELS[m], integer(num(r["parameters"])), timed(r, "epoch_minutes", 3),
                           timed(r, "inference_batch32_ms", 1), timed(r, "single_window_ms", 1),
                           integer(num(r["peak_gpu_memory_training_mib"])),
                           integer(num(r["peak_gpu_memory_inference_batch32_mib"]))])
    gpu = sorted({r["gpu"] for r in data.efficiency})
    torch_versions = sorted({r["torch"].split("+")[0] for r in data.efficiency})
    rounds = sorted({int(num(r["rounds"])) for r in data.efficiency if r.get("rounds")})
    timing = ""
    if rounds:
        steps = integer(num(rows[models[0]]["train_steps_measured"]))
        repeats = integer(num(rows[models[0]]["inference_repeats"]))
        warmup = num(rows[models[0]]["warmup_s"])
        warmup_text = "one second" if warmup == 1 else f"{warmup:g} s"
        timing = (f" Times are medians over {words(rounds[0])} rounds, with the range over the rounds in "
                  "parentheses. The models were measured in rotating order, and within a round each time is the "
                  f"median of {steps} training steps or {repeats} inference passes after {warmup_text} of "
                  "warm-up.")
    table.note = (f"Measured on one {', '.join(gpu)} with PyTorch {', '.join(torch_versions)}, batch of 32 windows "
                  "for training. Training time per epoch is estimated as the measured time of a training step multiplied "
                  "by the number of training batches, plus the scoring of the selection windows after each epoch." + timing
                  + " Peak memory is the largest value over the rounds. The parameter count of Graph WaveNet follows its "
                  "authors' implementation and includes 7,264 weights whose output the forecast does not use; without "
                  "them, FAR-GF-RC has 74.3\\% fewer parameters than Graph WaveNet.")
    return table


def training_table(data: Data) -> Table | None:
    finished = [r for r in data.training if r.get("status") == "finished"]
    if not finished:
        return None
    def group(r: dict) -> tuple:
        """(network rank, row rank, network, row name) of a training run."""
        network_rank = list(NETWORK_LABELS).index(r["network"])
        if r["role"] == "main":
            return network_rank, MODEL_ORDER.index(r["model"]), r["network"], MODEL_LABELS[r["model"]]
        if r["role"] == "ablation":
            return network_rank, len(MODEL_ORDER), r["network"], "Ablation variants"
        return network_rank, len(MODEL_ORDER) + 1, r["network"], "Withheld schedules"

    groups: dict = defaultdict(list)
    planned: dict = defaultdict(int)
    for r in data.training:
        planned[group(r)] += 1
    for r in finished:
        groups[group(r)].append(r)
    budgets = sorted({int(num(r["budget_epochs"])) for r in finished})
    extended = sorted({int(num(r["continued_to"])) for r in finished if r["continued_to"]})
    last_epoch = ", ".join(map(str, extended or budgets))
    header = [r"Network & Model & \makecell{Runs\\finished} & \makecell{Continued\\past budget} & "
              rf"\makecell{{Still improving\\at epoch {last_epoch}}} & "
              r"\makecell{Epochs\\trained} & \makecell{Best\\epoch} & \makecell{Median time\\per epoch (s)} & "
              r"\makecell{Wall time\\(h)}"]
    table = Table("training", "Training Runs, Epoch Budget and Wall Time", "tab:training", "llccccccc", header,
                  tabcolsep=3)
    previous: list = []
    shown: set = set()
    for key in sorted(groups):
        _, _, network, name = key
        rows = groups[key]
        grouped(table.body, network, previous)
        table.body.append([NETWORK_LABELS[network] if network not in shown else "", name,
                           f"{len(rows)} of {planned[key]}",
                           str(sum(1 for r in rows if r["continued_to"])),
                           str(sum(1 for r in rows if str(r.get("continued_still_falling")) == "True")),
                           spread(num(r["epochs_trained"]) for r in rows),
                           spread(num(r["best_epoch"]) for r in rows),
                           value(statistics.median(num(r["median_epoch_seconds"]) for r in rows), 0),
                           value(sum(num(r["queue_hours"]) for r in rows), 1)])
        shown.add(network)
    windows = sorted({budget.check_window(b) for b in budgets})
    last = ("the last epoch" if windows == [1] else
            f"the last {' or '.join(words(w) for w in windows)} epochs")
    table.note = (f"Every run had a budget of {', '.join(map(str, budgets))} epochs; a run whose selection MAE was "
                  f"still falling at the end of the budget (lowest value of {last} more than "
                  f"{fixed(100 * budget.TOLERANCE, 1)}\\% below the lowest of the earlier epochs) continued from its "
                  "last state"
                  + (f" to {', '.join(map(str, extended))} epochs" if extended else "")
                  + ", and the checkpoint with the lowest selection MAE over all epochs was kept. Still improving "
                  f"counts the continued runs that met the same criterion at epoch {last_epoch}. Wall time is the "
                  "time of the training jobs on one GPU, one job at a time. Median time per epoch covers training, "
                  "the scoring of the selection windows under both checkpoint rules and the saving of checkpoints, "
                  "and it reflects the clock rate of the GPU during the run, which dropped at times under sustained "
                  "load; cost comparisons therefore use the controlled measurement of Section~\\Mref{sec:cost}.")
    return table


TABLES_PER_NETWORK = (mae_table, rmse_table, confirmatory_table, differences_table, variability_table, groups_table,
                      availability_table, horizon_table, metrics_table, checkpoint_table)
UNCERTAINTY_FAMILY_LABELS = {"clean": "Clean", "iid": "IID", "tt": "TT", "gc": "GC", "persistent": "Persistent"}


def _per_seed_pooled(rows: list[dict], key, fields: tuple[str, ...]) -> dict:
    """Cell-weighted means pooled over the rows of each seed, then the mean over seeds, for each key."""
    sums: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
    for r in rows:
        cells = num(r["cells"])
        if cells <= 0:
            continue
        k = key(r)
        if k is None:
            continue
        acc = sums[k][r["seed"]]
        acc["cells"] += cells
        for f in fields:
            x = num(r[f])
            if f.startswith("rms") or f == "rmse":
                acc[f] += cells * x * x
            else:
                acc[f] += cells * x
    out = {}
    for k, seeds in sums.items():
        means = defaultdict(list)
        for acc in seeds.values():
            means["cells"].append(acc["cells"])
            for f in fields:
                v = acc[f] / acc["cells"]
                means[f].append(math.sqrt(v) if f.startswith("rms") or f == "rmse" else v)
        out[k] = {f: statistics.fmean(v) for f, v in means.items()}
        out[k]["seeds"] = len(seeds)
    return out


def scale_table(data: Data) -> Table | None:
    rows = data.uncertainty
    if not rows:
        return None
    header = [r"Condition & RMSE (mph) & \makecell{RMS of predicted\\scale (mph)} & "
              r"\makecell{RMS of\\standardized error} & \makecell{Inside 90\%\\interval (\%)} & "
              r"\makecell{Inside after\\rescaling (\%)} & \makecell{Rank correlation of\\scale and error}"]
    table = Table("scale", "Predicted Scale of FAR-GF-RC Against Its Forecast Errors on PEMS-BAY", "tab:scale",
                  "lcccccc", header, tabcolsep=3)
    previous: list = []
    for r in rows:
        grouped(table.body, r["family"], previous)
        table.body.append([r["label"], value(num(r["rmse_mean"]), 3), value(num(r["rms_sigma_mean"]), 3),
                           value(num(r["rms_z_mean"]), 2), value(100 * num(r["cover90_mean"]), 1),
                           value(100 * num(r["cover90_rescaled_mean"]), 1), value(num(r["spearman_mean"]), 2)])
    status = data.uncertainty_status
    seeds = status.get("seeds", [])
    factors = sorted(status.get("factors", {}).values())
    sd = {f: max(num(r[f"{f}_sd"]) for r in rows) for f in ("rms_z", "cover90", "cover90_rescaled", "spearman")}
    draws = sorted({int(num(r["draws"])) for r in rows})
    runs = (f"the FAR-GF-RC run of the main comparison (seed {seeds[0]})" if len(seeds) == 1 else
            f"the {words(len(seeds))} FAR-GF-RC runs of the main comparison (seeds "
            f"{', '.join(map(str, seeds[:-1]))} and {seeds[-1]})")
    spread_text = ("" if any(math.isnan(v) for v in sd.values()) else
                   " The largest standard deviations over runs are "
                   f"{fixed(sd['rms_z'], 2)} for the RMS of the standardized error, "
                   f"{fixed(100 * max(sd['cover90'], sd['cover90_rescaled']), 1)} percentage points for the "
                   f"coverage and {fixed(sd['spearman'], 2)} for the rank correlation.")
    table.note = (f"Mean over {runs}, each averaged over its mask draws "
                  f"({' or '.join(words(d) for d in draws)}). The predicted scale is the standard deviation of the "
                  "Gaussian predictive distribution of the training objective, in mph; the standardized error is "
                  "the forecast error divided by the predicted scale, and its root mean square (RMS) is 1 for a "
                  "calibrated scale. Inside 90\\% interval is the share of recorded speeds within the forecast "
                  "plus or minus 1.645 predicted scales. Rescaling multiplies the scale by one factor per run, "
                  "fitted on the calibration windows under clean history and every window-level condition, one "
                  "mask draw each ("
                  + (f"{fixed(factors[0], 2)} to {fixed(factors[-1], 2)}" if factors else "n/a")
                  + "). The rank correlation is Spearman's correlation between the predicted scale and the "
                  "absolute error over all forecast cells." + spread_text)
    return table


def reliability_history_table(data: Data) -> Table | None:
    rows = data.history_reliability
    if not rows:
        return None
    families = [f for f in ("iid", "tt", "gc", "persistent") if any(r["family"] == f for r in rows)]

    def key(r: dict):
        if r["family"] == "clean":
            return None
        band = "available" if r["kind"] == "available" else (int(num(r["gap_low"])), int(num(r["gap_high"])))
        return r["family"], band

    pooled = _per_seed_pooled(rows, key, ("mean_score", "share_below_005", "share_at_least_095"))
    bands = ["available"] + sorted({k[1] for k in pooled if k[1] != "available"})
    header = [r"History value & " + " & ".join(rf"\makecell{{{UNCERTAINTY_FAMILY_LABELS[f]}\\score}}"
                                                for f in families)
              + " & " + " & ".join(rf"\makecell{{{UNCERTAINTY_FAMILY_LABELS[f]}\\below 0.05 (\%)}}"
                                   for f in families)]
    table = Table("reliability_history", "Reliability Scores of FAR-GF-RC by History Availability and Elapsed Gap",
                  "tab:reliability_history", "l" + "c" * (2 * len(families)), header, tabcolsep=3)
    for band in bands:
        label = "Available" if band == "available" else (
            f"Unavailable, gap {band[0]}" if band[0] == band[1] else f"Unavailable, gap {band[0]}--{band[1]}")
        cells = [label]
        cells += [value(pooled[(f, band)]["mean_score"], 3) if (f, band) in pooled else "--" for f in families]
        cells += [value(100 * pooled[(f, band)]["share_below_005"], 1) if (f, band) in pooled else "--"
                  for f in families]
        table.body.append(cells)
    table.note = ("Mean reliability score of the history cells of the test windows, and the share of scores below "
                  "0.05, for available cells and for unavailable cells by elapsed gap (steps of 5 min since the "
                  "last available value), pooled over the conditions of each failure family and their mask draws, "
                  "per FAR-GF-RC run and then averaged over the runs. A dash marks a gap that does not occur in a "
                  "family.")
    return table


def reliability_latest_table(data: Data) -> Table | None:
    rows = data.latest_reliability
    if not rows:
        return None
    order: list = []
    for r in data.uncertainty:
        if r["family"] != "clean":
            order.append((r["pass"], r["label"], r["family"]))

    def key(r: dict):
        return r["pass"], int(num(r["latest_available"]))

    pooled = _per_seed_pooled(rows, key, ("mae", "rms_sigma"))
    low: dict = defaultdict(lambda: defaultdict(float))
    for r in rows:
        if int(num(r["latest_available"])) == 0 and num(r["cells"]) > 0:
            acc = low[(r["pass"], r["seed"])]
            acc["all"] += num(r["cells"])
            if num(r["score_low"]) == 0.0:
                acc["low"] += num(r["cells"])
    below_by_pass: dict = defaultdict(list)
    for (p, _), acc in low.items():
        below_by_pass[p].append(acc["low"] / acc["all"])
    below = {p: statistics.fmean(v) for p, v in below_by_pass.items()}
    share = {}
    for p, _, _ in order:
        a, u = pooled.get((p, 1)), pooled.get((p, 0))
        if a and u:
            share[p] = u["cells"] / (a["cells"] + u["cells"])
    header = [r"Condition & \makecell{Latest value\\unavailable (\%)} & \makecell{MAE, latest\\available (mph)} & "
              r"\makecell{MAE, latest\\unavailable (mph)} & \makecell{RMS scale, latest\\available (mph)} & "
              r"\makecell{RMS scale, latest\\unavailable (mph)} & \makecell{Score below 0.05,\\latest unavailable (\%)}"]
    table = Table("reliability_latest", "Forecast Errors and Predicted Scale of FAR-GF-RC by the Availability of "
                  "Each Sensor's Latest History Value", "tab:reliability_latest", "lcccccc", header, tabcolsep=3)
    previous: list = []
    for p, label, family in order:
        a, u = pooled.get((p, 1)), pooled.get((p, 0))
        grouped(table.body, family, previous)
        table.body.append([label, value(100 * share[p], 1) if p in share else "n/a",
                           value(a["mae"], 3) if a else "n/a", value(u["mae"], 3) if u else "n/a",
                           value(a["rms_sigma"], 3) if a else "n/a", value(u["rms_sigma"], 3) if u else "n/a",
                           value(100 * below[p], 1) if p in below else "n/a"])
    table.note = ("Forecast cells of the test windows grouped by whether the latest history value of their sensor "
                  "is available to the model, pooled over the mask draws, per FAR-GF-RC run and then averaged over "
                  "the runs. RMS scale is the root mean square of the predicted scale. Score below 0.05 is the share of the "
                  "forecast cells with an unavailable latest value whose reliability score for that value is below "
                  "0.05. Because the cells are pooled over the draws, an MAE can differ slightly from the mean of the "
                  "per-draw MAEs in Table~\\Mref{tab:availability_pems-bay}.")
    return table


# ---------------------------------------------------------------------- design
def condition_label(pems_bay: config.Condition, metr_la: config.Condition) -> str:
    """Name of a condition on PEMS-BAY, with the name on METR-LA in parentheses when the two differ."""
    return pems_bay.name if pems_bay.name == metr_la.name else f"{pems_bay.name} ({metr_la.name})"


def removal_share(condition: config.Condition, nodes: int) -> float:
    """Expected percentage of the history cells of a window that a condition selects for removal."""
    if condition.family == "iid":
        return 100.0 * condition.rate
    if condition.family == "tt":
        sensors = config.round_half_up(condition.fraction * nodes)
        return 100.0 * sensors * condition.steps / (nodes * config.HISTORY_STEPS)
    if condition.family == "gc":
        return 100.0 * condition.size / nodes
    return 0.0


def removed_cells(pems_bay: config.Condition, metr_la: config.Condition) -> str:
    """Which history cells a condition removes, in words."""
    if pems_bay.family == "iid":
        return f"each cell, probability {pems_bay.rate:g}"
    if pems_bay.family == "tt":
        which = "all" if pems_bay.steps == config.HISTORY_STEPS else "last"
        return f"{which} {pems_bay.steps} steps of {100 * pems_bay.fraction:g}\\% of sensors"
    if pems_bay.family == "gc":
        return f"all steps, cluster of {pems_bay.size} ({metr_la.size})"
    return "none"


def network_conditions() -> tuple[list, list, int, int]:
    nodes_pb, nodes_ml = config.DATASETS["pems-bay"]["nodes"], config.DATASETS["metr-la"]["nodes"]
    return config.conditions(nodes_pb), config.conditions(nodes_ml), nodes_pb, nodes_ml


def conditions_table(data: Data) -> Table | None:
    if data.design is None:
        return None
    pems_bay, metr_la, nodes_pb, nodes_ml = network_conditions()
    header = [r"Condition & History removed & \makecell{PEMS-BAY\\(\%)} & \makecell{METR-LA\\(\%)}"]
    table = Table("conditions", "Failure Conditions and Share of History Cells Selected for Removal",
                  "tab:conditions", "llcc", header, wide=False, tabcolsep=3)
    previous: list = []
    for a, b in zip(pems_bay, metr_la):
        grouped(table.body, a.family, previous)
        table.body.append([condition_label(a, b), removed_cells(a, b), value(removal_share(a, nodes_pb), 2),
                           value(removal_share(b, nodes_ml), 2)])
    grouped(table.body, "persistent", previous)
    for level in outages.LEVELS:
        if level.share is None:
            text, share = "outages, natural share", data.design["natural_share"]
        else:
            text, share = f"outages, {100 * level.share:g}\\% of time", level.share
        table.body.append(f"{level.name} & {text} & \\multicolumn{{2}}{{c}}{{{value(100 * share, 2)}}} \\\\")
    table.note = ("Expected share of a window's history cells selected for removal, before intersection with native "
                  "availability; for persistent outages, the long-run share of sensor time out of service. METR-LA "
                  "cluster sizes in parentheses.")
    return table


def curriculum_table(data: Data) -> Table:
    stages = config.CURRICULUM_STAGES
    ends = [config.round_half_up(share * config.EPOCHS) for share, _ in stages]
    starts = [1] + [end + 1 for end in ends[:-1]]
    average = curriculum.average_frequencies()
    middle = curriculum.probabilities("fixed-middle", 1)
    pems_bay, metr_la, _, _ = network_conditions()
    k = len(stages)
    header = [rf" & \multicolumn{{{k}}}{{c}}{{Progressive schedule, epochs}} & \multicolumn{{2}}{{c}}{{Variants}}",
              rf"\cmidrule(lr){{2-{k + 1}}}\cmidrule(lr){{{k + 2}-{k + 3}}}",
              "Condition & " + " & ".join(f"{s} to {e}" for s, e in zip(starts, ends))
              + " & Uniform mixed & Fixed severity"]
    table = Table("curriculum", "Probability That a Training Minibatch Receives Each Condition", "tab:curriculum",
                  "l" + "c" * (k + 2), header)
    for c, (a, b) in enumerate(zip(pems_bay, metr_la)):
        table.body.append([condition_label(a, b)] + [value(probs[c], 2) for _, probs in stages]
                          + [value(average[c], 3), value(middle[c], 3)])
    table.note = (f"Each minibatch of {config.BATCH_SIZE} windows receives one condition, drawn with these "
                  "probabilities; every window of the minibatch then receives its own mask of that condition. "
                  "Cluster sizes on METR-LA are given in parentheses. Uniform mixed training uses the average "
                  f"frequencies of the progressive schedule over its {config.EPOCHS} epochs from the first epoch; "
                  "fixed-severity training assigns the average share of each family to its middle severity in every "
                  f"epoch. A run continued beyond epoch {config.EPOCHS} keeps the probabilities of its last stage, so "
                  "the frequencies over all its epochs then differ between the progressive schedule and uniform mixed "
                  "training. The withheld-condition schedules set the probabilities of the withheld conditions to zero and "
                  "renormalize each stage.")
    return table


TABLES = (conditions_table, curriculum_table, recommendation_table, ablation_table, ablation_conditions_table,
          held_out_table, efficiency_table, training_table, scale_table, reliability_history_table,
          reliability_latest_table)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, required=True, help="folder written by sensordrop.results")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    data = Data(args.results)
    args.out.mkdir(parents=True, exist_ok=True)
    written, skipped = [], []
    builders = [(f, n) for n in NETWORK_LABELS for f in TABLES_PER_NETWORK] + [(f, None) for f in TABLES]
    for builder, network in builders:
        table = builder(data) if network is None else builder(data, network)
        name = builder.__name__.removesuffix("_table") + ("" if network is None else f"_{network}")
        if table is None:
            skipped.append(name)
            continue
        (args.out / f"{table.name}.tex").write_text(table.render(), encoding="utf-8")
        written.append(table.name)
    (args.out / "tables.json").write_text(json.dumps({"written": written, "skipped": skipped}, indent=1))
    print(f"{len(written)} tables written to {args.out}; skipped: {', '.join(skipped) or 'none'}")


if __name__ == "__main__":
    main()
