"""Figures of the study, drawn from the files of sensordrop.results.

Each figure is written to --out as a vector PDF sized to the IEEE page (one
column 3.45 in, two columns 7.16 in), with serif text of 6 to 7 pt, and as a
PNG preview at 300 dpi in --out/preview. Every model keeps one color and one
marker in all figures. A figure whose runs are absent from the results is not
drawn; figures.json lists the figures drawn and skipped.

Figures:
  architecture      structure of FAR-GF-RC as a flowchart (drawn without results)
  mae_conditions    MAE per condition and model, both networks
  differences       confirmatory differences from FAR-GF-RC with 95% intervals
  horizon           MAE per forecast lead under clean history and the most severe conditions
  persistent        increase over clean MAE, independent dropout against persistent outages
  failed_sensors    increase of the failed sensors' MAE over clean MAE under TT and GC failure
  degradation       increase of the overall MAE over clean MAE within each failure family
  ablation          ablation differences per failure family with 95% intervals
  efficiency        training time, inference time and memory against the number of sensors,
                    with the range over the measurement rounds
  scale_calibration predicted scale of FAR-GF-RC against its errors, and interval coverage
  reliability_trace one sensor under a persistent outage: speed, forecast, interval and reliability

Usage: python -m sensordrop.figures --results <results folder> --out <figures folder>
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402

from .results import CONFIRMATORY, FAILURE_FAMILIES, REFERENCE, pass_order  # noqa: E402
from .tables import (FAMILY_LABELS, MODEL_LABELS, MODEL_ORDER, NETWORK_LABELS, VARIANT_LABELS,  # noqa: E402
                     VARIANT_ORDER, Data, mean_over, num, sd_over)

COLUMN, PAGE = 3.45, 7.16
COLORS = {"far-gf-rc": "#000000", "graph-wavenet": "#2c6e9e", "fill-gwn": "#7fb2d6", "dcrnn": "#a6611a",
          "ms-gru": "#c9a227"}
MARKERS = {"far-gf-rc": "o", "graph-wavenet": "s", "fill-gwn": "D", "dcrnn": "^", "ms-gru": "v"}
EDGE = "#404040"
GRID = "#d9d9d9"
STYLE = {
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
    "legend.fontsize": 6, "axes.linewidth": 0.5, "lines.linewidth": 0.8, "lines.markersize": 3.5,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "errorbar.capsize": 1.5, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
    "axes.titlepad": 4, "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
}


def model_kwargs(model: str) -> dict:
    return {"color": COLORS[model], "marker": MARKERS[model], "markeredgecolor": EDGE if model != REFERENCE else
            COLORS[model], "markeredgewidth": 0.3, "label": MODEL_LABELS[model]}


def grid(ax, axis: str = "y") -> None:
    ax.grid(axis=axis, color=GRID, linewidth=0.3)
    ax.set_axisbelow(True)


def legend(fig, models: list[str], y: float = 1.0) -> None:
    handles = [plt.Line2D([], [], linestyle="none", markersize=3.5, **model_kwargs(m)) for m in models]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, y), ncol=len(handles), handletextpad=0.3,
               columnspacing=1.2, borderaxespad=0.1)


def layout(fig, **kwargs) -> None:
    fig.tight_layout(pad=0.4, **kwargs)


def offsets(n: int, width: float = 0.56) -> list[float]:
    return [0.0] if n == 1 else [width * (i / (n - 1) - 0.5) for i in range(n)]


def save(fig, out: Path, name: str) -> None:
    fig.savefig(out / f"{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(out / "preview" / f"{name}.png", dpi=300)
    plt.close(fig)


def networks(data: Data) -> list[str]:
    return [n for n in NETWORK_LABELS if REFERENCE in data.models(n)]


def condition_axis(ax, labels: list[str], families: list[str]) -> list[float]:
    """x positions of conditions with a gap between failure families; sets the tick labels."""
    x, position, previous = [], 0.0, None
    for family in families:
        if previous is not None and family != previous:
            position += 0.6
        x.append(position)
        position += 1.0
        previous = family
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_xlim(x[0] - 0.6, x[-1] + 0.6)
    return x


# ---------------------------------------------------------------------- figures
def mae_conditions(data: Data, out: Path) -> bool:
    nets = networks(data)
    if not nets:
        return False
    fig, axes = plt.subplots(1, len(nets), figsize=(PAGE, 2.2), squeeze=False)
    shown: list[str] = []
    for ax, network in zip(axes[0], nets):
        conditions = [(k, lab, f) for k, lab, f in pass_order(network) if f != "persistent"]
        x = condition_axis(ax, [lab for _, lab, _ in conditions], [f for _, _, f in conditions])
        models = data.models(network)
        for dx, m in zip(offsets(len(models)), models):
            rows = [data.main.get((network, m, "best", k)) for k, _, _ in conditions]
            ax.errorbar([xi + dx for xi in x], [num(r["mae_mean"]) if r else math.nan for r in rows],
                        yerr=[num(r["mae_sd"]) if r else math.nan for r in rows], linestyle="none",
                        elinewidth=0.5, **model_kwargs(m))
            if m not in shown:
                shown.append(m)
        ax.set_title(f"{NETWORK_LABELS[network]}")
        ax.set_ylabel("MAE (mph)")
        grid(ax)
    legend(fig, [m for m in MODEL_ORDER if m in shown])
    layout(fig, w_pad=1.5)
    save(fig, out, "mae_conditions")
    return True


def differences(data: Data, out: Path) -> bool:
    nets = [n for n in networks(data) if data.compared(n, ("confirmatory",))]
    if not nets:
        return False
    fig, axes = plt.subplots(1, len(nets), figsize=(PAGE, 2.2), squeeze=False)
    shown: list[str] = []
    for ax, network in zip(axes[0], nets):
        rows = data.compared(network, ("confirmatory",))
        conditions = [(k, lab, f) for k, lab, f in pass_order(network) if f != "persistent"]
        x = condition_axis(ax, [lab for _, lab, _ in conditions], [f for _, _, f in conditions])
        baselines = [b for b in CONFIRMATORY[network] if any(o == b for o, _ in rows)]
        ax.axhline(0.0, color=EDGE, linewidth=0.5)
        for dx, b in zip(offsets(len(baselines), 0.4), baselines):
            r = [rows.get((b, k)) for k, _, _ in conditions]
            mean = [num(v["mean"]) if v else math.nan for v in r]
            low = [m - num(v["low"]) if v else math.nan for m, v in zip(mean, r)]
            high = [num(v["high"]) - m if v else math.nan for m, v in zip(mean, r)]
            ax.errorbar([xi + dx for xi in x], mean, yerr=[low, high], linestyle="none", elinewidth=0.5,
                        **model_kwargs(b))
            if b not in shown:
                shown.append(b)
        ax.set_title(f"{NETWORK_LABELS[network]}")
        ax.set_ylabel("Baseline minus FAR-GF-RC (mph)")
        grid(ax)
    legend(fig, [m for m in MODEL_ORDER if m in shown])
    layout(fig, w_pad=1.5)
    save(fig, out, "differences")
    return True


def horizon(data: Data, out: Path) -> bool:
    nets = networks(data)
    if not nets:
        return False
    leads = list(range(1, 13))
    fig, axes = plt.subplots(len(nets), 4, figsize=(PAGE, 1.6 * len(nets) + 0.35), squeeze=False, sharex=True)
    shown: list[str] = []
    for row, network in zip(axes, nets):
        order = pass_order(network)
        chosen = [order[0]] + [[o for o in order if o[2] == fam][-1] for fam in FAILURE_FAMILIES]
        for ax, (key, label, _) in zip(row, chosen):
            for m in data.models(network):
                r = data.main.get((network, m, "best", key))
                if r is None:
                    continue
                ax.plot([5 * h for h in leads], [num(r[f"mae_lead{h}_mean"]) for h in leads], markersize=2.2,
                        **model_kwargs(m))
                if m not in shown:
                    shown.append(m)
            ax.set_title(f"{NETWORK_LABELS[network]}, {label}")
            ax.set_xticks([5, 15, 30, 45, 60])
            grid(ax)
        row[0].set_ylabel("MAE (mph)")
    for ax in axes[-1]:
        ax.set_xlabel("Forecast horizon (min)")
    legend(fig, [m for m in MODEL_ORDER if m in shown])
    layout(fig, w_pad=0.8, h_pad=0.8)
    save(fig, out, "horizon")
    return True


def _per_seed(data: Data) -> dict:
    seed = defaultdict(dict)
    for r in data.seed_rows:
        if r["role"] == "main" and r["checkpoint"] == "best":
            seed[(r["network"], r["run"], r["pass"])][r["seed"]] = r
    return seed


def persistent(data: Data, out: Path) -> bool:
    seed = _per_seed(data)
    nets = [n for n in networks(data) if (n, REFERENCE, "persistent-10") in seed]
    if not nets:
        return False
    pairs = (("iid-10", "persistent-10", 10), ("iid-30", "persistent-30", 30))
    fig, axes = plt.subplots(1, len(nets), figsize=(PAGE if len(nets) > 1 else COLUMN, 2.0), squeeze=False)
    shown: list[str] = []
    for ax, network in zip(axes[0], nets):
        for m in data.models(network):
            clean = seed.get((network, m, "clean"), {})
            for index, linestyle in ((0, "-"), (1, "--")):
                means, sds, shares = [], [], []
                for pair in pairs:
                    rows = seed.get((network, m, pair[index]), {})
                    increase = [num(rows[s]["mae"]) - num(clean[s]["mae"]) for s in rows if s in clean]
                    means.append(mean_over(increase))
                    sds.append(sd_over(increase))
                    shares.append(pair[2])
                kwargs = model_kwargs(m)
                if index == 1:
                    kwargs["markerfacecolor"] = "white"
                ax.errorbar(shares, means, yerr=sds, linestyle=linestyle, elinewidth=0.5, **kwargs)
            if m not in shown:
                shown.append(m)
        ax.set_xticks([10, 30])
        ax.set_xlim(5, 35)
        ax.set_xlabel("Share of sensor time removed (%)")
        ax.set_ylabel("Increase over clean MAE (mph)")
        ax.set_title(NETWORK_LABELS[network])
        grid(ax)
    styles = [plt.Line2D([], [], color=EDGE, linestyle="-", marker="o", markerfacecolor=EDGE, markeredgecolor=EDGE,
                         markersize=3.5, markeredgewidth=0.3, label="Independent dropout (IID)"),
              plt.Line2D([], [], color=EDGE, linestyle="--", marker="o", markerfacecolor="white",
                         markeredgecolor=EDGE, markersize=3.5, markeredgewidth=0.5, label="Persistent outages")]
    layout(fig, w_pad=1.5)
    legend(fig, [m for m in MODEL_ORDER if m in shown], y=1.07)
    fig.legend(handles=styles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handletextpad=0.3,
               columnspacing=1.2, borderaxespad=0.1, handlelength=2.4)
    save(fig, out, "persistent")
    return True


def failed_sensors(data: Data, out: Path) -> bool:
    seed = _per_seed(data)
    nets = networks(data)
    if not nets:
        return False
    fig, axes = plt.subplots(1, 2 * len(nets), figsize=(PAGE, 1.95), squeeze=False)
    shown: list[str] = []
    panels = [(n, fam) for n in nets for fam in ("tt", "gc")]
    for ax, (network, family) in zip(axes[0], panels):
        conditions = [(k, lab) for k, lab, f in pass_order(network) if f == family]
        for m in data.models(network):
            clean = seed.get((network, m, "clean"), {})
            means, sds = [], []
            for k, _ in conditions:
                rows = seed.get((network, m, k), {})
                increase = [100.0 * (num(rows[s]["mae_group0"]) / num(clean[s]["mae"]) - 1.0) for s in rows
                            if s in clean]
                means.append(mean_over(increase))
                sds.append(sd_over(increase))
            ax.errorbar(range(len(conditions)), means, yerr=sds, elinewidth=0.5, **model_kwargs(m))
            if m not in shown:
                shown.append(m)
        ax.set_xticks(range(len(conditions)))
        ax.set_xticklabels([lab for _, lab in conditions])
        ax.set_xlim(-0.4, len(conditions) - 0.6)
        ax.set_title(f"{NETWORK_LABELS[network]}, {FAMILY_LABELS[family]} failure")
        grid(ax)
    axes[0][0].set_ylabel("Failed sensors, increase over\nclean MAE (%)")
    legend(fig, [m for m in MODEL_ORDER if m in shown])
    layout(fig, w_pad=0.8)
    save(fig, out, "failed_sensors")
    return True


def degradation(data: Data, out: Path) -> bool:
    seed = _per_seed(data)
    nets = networks(data)
    if not nets:
        return False
    fig, axes = plt.subplots(len(nets), len(FAILURE_FAMILIES), figsize=(PAGE, 1.65 * len(nets) + 0.35),
                             squeeze=False)
    shown: list[str] = []
    for row, network in zip(axes, nets):
        for ax, family in zip(row, FAILURE_FAMILIES):
            conditions = [(k, lab) for k, lab, f in pass_order(network) if f == family]
            for m in data.models(network):
                clean = seed.get((network, m, "clean"), {})
                means, sds = [], []
                for k, _ in conditions:
                    rows = seed.get((network, m, k), {})
                    increase = [100.0 * (num(rows[s]["mae"]) / num(clean[s]["mae"]) - 1.0) for s in rows
                                if s in clean]
                    means.append(mean_over(increase))
                    sds.append(sd_over(increase))
                ax.errorbar(range(len(conditions)), means, yerr=sds, elinewidth=0.5, **model_kwargs(m))
                if m not in shown:
                    shown.append(m)
            ax.set_xticks(range(len(conditions)))
            ax.set_xticklabels([lab for _, lab in conditions])
            ax.set_xlim(-0.4, len(conditions) - 0.6)
            ax.set_title(f"{NETWORK_LABELS[network]}, {FAMILY_LABELS[family]} failure")
            grid(ax)
        row[0].set_ylabel("Increase over clean MAE (%)")
    legend(fig, [m for m in MODEL_ORDER if m in shown])
    layout(fig, w_pad=0.8, h_pad=0.8)
    save(fig, out, "degradation")
    return True


def ablation(data: Data, out: Path) -> bool:
    rows = {(r["other"], r["pass"]): r for r in data.comparisons if r["kind"] == "ablation"}
    variants = [v for v in VARIANT_ORDER if any(o.endswith(f"__{v}") for o, _ in rows)]
    if not variants:
        return False
    families = ("clean",) + FAILURE_FAMILIES
    fig, axes = plt.subplots(1, len(families), figsize=(PAGE - 0.06, 0.25 * len(variants) + 0.75), sharey=True,
                             squeeze=False)
    y = list(range(len(variants)))[::-1]
    for ax, family in zip(axes[0], families):
        ax.axvline(0.0, color=EDGE, linewidth=0.5)
        for yi, v in zip(y, variants):
            r = rows.get((f"{REFERENCE}__{v}", f"family-{family}"))
            if r is None:
                continue
            mean, low, high = num(r["mean"]), num(r["low"]), num(r["high"])
            xerr = None if math.isnan(low) else [[mean - low], [high - mean]]
            ax.errorbar([mean], [yi], xerr=xerr, color="#000000", marker="o", markersize=3, elinewidth=0.5,
                        linestyle="none")
        ax.set_title("Clean history" if family == "clean" else f"{FAMILY_LABELS[family]} conditions")
        grid(ax, "x")
    axes[0][0].set_yticks(y)
    axes[0][0].set_yticklabels([VARIANT_LABELS[v] for v in variants])
    axes[0][0].set_ylim(-0.6, len(variants) - 0.4)
    fig.supxlabel("Variant minus FAR-GF-RC, averaged over the conditions of each panel (mph)", fontsize=7)
    layout(fig, w_pad=0.8)
    save(fig, out, "ablation")
    return True


def efficiency(data: Data, out: Path) -> bool:
    if not data.efficiency:
        return False
    by_model = defaultdict(list)
    for r in data.efficiency:
        by_model[r["model"]].append(r)
    panels = (("epoch_minutes", "Estimated training time\nper epoch (min)"), ("inference_batch32_ms", "Inference, 32 windows (ms)"),
              ("single_window_ms", "Inference, one window (ms)"),
              ("peak_gpu_memory_training_mib", "Peak memory in training (MiB)"))
    fig, axes = plt.subplots(1, len(panels), figsize=(PAGE, 1.9), squeeze=False)
    models = [m for m in MODEL_ORDER if m in by_model]
    for ax, (column, title) in zip(axes[0], panels):
        for m in models:
            rows = sorted(by_model[m], key=lambda r: int(r["sensors"]))
            x = [int(r["sensors"]) for r in rows]
            y = [num(r[column]) for r in rows]
            ax.plot(x, y, **model_kwargs(m))
            if all(r.get(f"{column}_min") not in (None, "") for r in rows):
                below = [v - num(r[f"{column}_min"]) for v, r in zip(y, rows)]
                above = [num(r[f"{column}_max"]) - v for v, r in zip(y, rows)]
                ax.errorbar(x, y, yerr=[below, above], linestyle="none", color=COLORS[m], elinewidth=0.5,
                            capsize=1.2, capthick=0.5)
        sensors = sorted({int(r["sensors"]) for r in data.efficiency})
        ax.set_xticks(sensors)
        ax.set_xlabel("Sensors")
        ax.set_ylabel(title)
        ax.set_ylim(bottom=0)
        grid(ax)
    legend(fig, models)
    layout(fig, w_pad=1.5)
    save(fig, out, "efficiency")
    return True


CALIBRATION_PASSES = (("clean", "Clean", "#000000", "o"), ("iid-50", "IID-50", "#7b3294", "s"),
                      ("tt-75-12", "TT-75/12", "#c2a5cf", "^"), ("gc-32", "GC-32", "#008837", "D"),
                      ("persistent-30", "Persistent-30", "#a6dba0", "v"))
MIN_BIN_CELLS = 10_000
TRACE_MARGIN_STEPS = 72  # steps shown before and after the outage in the reliability trace


def scale_calibration(data: Data, out: Path) -> bool:
    if not data.scale_bins or not data.uncertainty:
        return False
    fig, axes = plt.subplots(1, 2, figsize=(PAGE, 2.3), gridspec_kw={"width_ratios": [1.0, 1.6]})
    ax = axes[0]
    pooled = defaultdict(lambda: [0.0, 0.0, 0.0])
    for r in data.scale_bins:
        cells = num(r["cells"])
        if cells > 0:
            acc = pooled[(r["pass"], num(r["sigma_low"]))]
            acc[0] += cells
            acc[1] += cells * num(r["rmse"]) ** 2
            acc[2] += cells * num(r["rms_sigma"]) ** 2
    low, high = math.inf, 0.0
    for key, label, color, marker in CALIBRATION_PASSES:
        bins = sorted((edge, v) for (p, edge), v in pooled.items() if p == key and v[0] >= MIN_BIN_CELLS)
        if not bins:
            continue
        x = [math.sqrt(v[2] / v[0]) for _, v in bins]
        y = [math.sqrt(v[1] / v[0]) for _, v in bins]
        low, high = min(low, *x, *y), max(high, *x, *y)
        ax.plot(x, y, color=color, marker=marker, markeredgecolor=EDGE, markeredgewidth=0.3, label=label)
    ax.plot([low, high], [low, high], color=EDGE, linewidth=0.5, linestyle="--", zorder=0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ticks = [v for v in (0.25, 0.5, 1, 2, 5, 10, 20, 50) if low / 1.2 <= v <= high * 1.2]
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
        axis.set_major_formatter(matplotlib.ticker.FixedFormatter([f"{v:g}" for v in ticks]))
        axis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel("RMS of predicted scale in bin (mph)")
    ax.set_ylabel("RMSE in bin (mph)")
    ax.legend(loc="upper left", handlelength=1.6)
    grid(ax, "both")

    ax = axes[1]
    rows = data.uncertainty
    xs = list(range(len(rows)))
    ax.axhline(90.0, color=EDGE, linewidth=0.5, linestyle="--", zorder=0)
    shift = 0.15
    ax.errorbar([x - shift for x in xs], [100 * num(r["cover90_mean"]) for r in rows],
                yerr=[100 * num(r["cover90_sd"]) for r in rows],
                linestyle="none", marker="o", color="#000000", label="Predicted scale")
    ax.errorbar([x + shift for x in xs], [100 * num(r["cover90_rescaled_mean"]) for r in rows],
                yerr=[100 * num(r["cover90_rescaled_sd"]) for r in rows], linestyle="none", marker="o",
                markerfacecolor="white", color="#000000", label="Rescaled on calibration windows")
    ax.set_xticks(xs)
    ax.set_xticklabels([r["label"] for r in rows], rotation=45, ha="right")
    ax.set_ylabel("Recorded speeds inside the 90% interval (%)")
    ax.legend(loc="lower left")
    grid(ax)
    layout(fig, w_pad=1.5)
    save(fig, out, "scale_calibration")
    return True


def reliability_trace(data: Data, out: Path) -> bool:
    info_path = data.trace_file.with_suffix(".json")
    if not data.trace_file.exists() or not info_path.exists():
        return False
    info = json.loads(info_path.read_text())
    with np.load(data.trace_file) as arrays:
        t = {k: arrays[k] for k in arrays.files}
    leads = list(t["leads"])
    k = leads.index(3)
    first, end = int(info["episode_first_row"]), int(info["episode_end_row"])
    origins = t["origins"].astype(np.int64)
    keep = (origins - 1 >= first - TRACE_MARGIN_STEPS) & (origins - 1 < end + TRACE_MARGIN_STEPS)
    hours = lambda rows: (rows - first) / 12.0  # noqa: E731
    target_rows = origins[keep] + (leads[k] - 1)
    valid = t["valid"][keep, k]
    forecast, sigma, target = t["forecast"][keep, k], t["sigma"][keep, k], t["target"][keep, k]
    fig, axes = plt.subplots(2, 1, figsize=(COLUMN, 2.7), sharex=True, gridspec_kw={"height_ratios": [1.6, 1.0]})
    latest_rows = origins[keep] - 1
    outage = np.concatenate([[False], ~t["available"][keep].astype(bool), [False]]).astype(np.int8)
    changes = np.flatnonzero(np.diff(outage))
    for begin, stop in zip(changes[::2], changes[1::2]):
        for ax in axes:
            ax.axvspan(hours(latest_rows[begin]), hours(latest_rows[stop - 1] + 1), color=GRID, linewidth=0, zorder=0)
    ax = axes[0]
    x = hours(target_rows)
    ax.fill_between(x, forecast - 1.645 * sigma, forecast + 1.645 * sigma, color="#7fb2d6", alpha=0.5, linewidth=0,
                    label="90% interval")
    ax.plot(x, np.where(valid, target, np.nan), color="#000000", linewidth=0.7, label="Recorded speed")
    ax.plot(x, forecast, color="#2c6e9e", linewidth=0.7, label="15-min forecast")
    ax.set_ylabel("Speed (mph)")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, handlelength=1.4, columnspacing=0.8)
    grid(ax)
    ax = axes[1]
    ax.plot(hours(latest_rows), t["score"][keep], color="#000000", linewidth=0.7)
    ax.set_ylim(-0.05, 1.05)
    ax.set_ylabel("Reliability of\nlatest value")
    ax.set_xlabel("Time from the start of the outage (h)")
    grid(ax)
    layout(fig, h_pad=0.4)
    save(fig, out, "reliability_trace")
    return True


# Flowchart shapes: one role per shape and color, with a vertical gradient from
# the light color at the top to the medium color at the bottom.
FLOW = {
    "process": ("#B8E3DA", "#5FB3A3", "#3F8F80"),   # rectangle, a computation step
    "data": ("#FFF2B3", "#FFD54F", "#D6B03A"),      # parallelogram, data in or out
    "support": ("#C6E0FF", "#66AAFF", "#4A86D6"),   # stadium, a graph support
    "training": ("#D6D3F2", "#8F89DD", "#6C66B8"),  # hexagon, an output used only in training
}
FLOW_ARROW = "#262626"
FLOW_STRIPS = 40


def _flow_patch(kind: str, x0: float, y0: float, w: float, h: float):
    if kind == "process":
        return Rectangle((x0, y0), w, h)
    if kind == "data":
        s = 0.18 * h
        return Polygon([(x0 + s, y0 + h), (x0 + w, y0 + h), (x0 + w - s, y0), (x0, y0)], closed=True)
    if kind == "support":
        return FancyBboxPatch((x0, y0), w, h, boxstyle=f"round,pad=0,rounding_size={h / 2}")
    if kind == "training":
        s = 0.25 * h
        return Polygon([(x0, y0 + h / 2), (x0 + s, y0 + h), (x0 + w - s, y0 + h), (x0 + w, y0 + h / 2),
                        (x0 + w - s, y0), (x0 + s, y0)], closed=True)
    raise ValueError(f"unknown flowchart shape {kind}")


def _flow_box(ax, kind: str, x0: float, y0: float, w: float, h: float, text: str) -> None:
    """A shape with a vertical gradient fill (vector strips clipped to the shape), a thin border and black text."""
    light, medium, edge = (to_rgb(c) for c in FLOW[kind])
    outline = _flow_patch(kind, x0, y0, w, h)
    outline.set(facecolor="none", edgecolor=edge, linewidth=0.6, zorder=3)
    ax.add_patch(outline)
    step = h / FLOW_STRIPS
    for k in range(FLOW_STRIPS):
        f = (k + 0.5) / FLOW_STRIPS
        color = tuple(a + (b - a) * f for a, b in zip(light, medium))
        # each strip reaches into the next one, which is drawn over it, so no seam shows between strips
        strip = Rectangle((x0, y0 + h - (k + 1) * step - (step if k < FLOW_STRIPS - 1 else 0.0)), w,
                          step * (2 if k < FLOW_STRIPS - 1 else 1), facecolor=color, edgecolor="none", zorder=2)
        ax.add_patch(strip)
        strip.set_clip_path(outline)
    ax.text(x0 + w / 2, y0 + h / 2, text, ha="center", va="center", fontsize=6.5, color="black", zorder=4,
            linespacing=1.3)


def _flow_arrow(ax, *points: tuple[float, float], label: str = "", offset: tuple[float, float] = (0.0, 0.06)) -> None:
    """A thin dark arrow along a polyline, with its head at the last point and an optional label."""
    if len(points) > 2:
        xs, ys = zip(*points[:-1])
        ax.plot(xs, ys, color=FLOW_ARROW, linewidth=0.6, solid_joinstyle="miter", solid_capstyle="butt", zorder=5)
    ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>", mutation_scale=5.5, linewidth=0.6,
                                 color=FLOW_ARROW, shrinkA=0, shrinkB=0, zorder=5))
    if label:
        (xa, ya), (xb, yb) = points[-2], points[-1]
        ax.text((xa + xb) / 2 + offset[0], (ya + yb) / 2 + offset[1], label, ha="center", va="bottom",
                fontsize=6.5, color="black", zorder=6)


def architecture(data: Data, out: Path) -> bool:
    """Structure of FAR-GF-RC: inputs, reliability gating, encoder, graph layers, decoder and outputs."""
    width, height = PAGE - 0.10, 1.98  # the axes fill the figure, so the saved width is this plus the padding
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.set_axis_off()
    main, upper, lower = (0.74, 0.50), (1.50, 0.44), (0.04, 0.42)  # bottom and height of the three rows
    mid = main[0] + main[1] / 2
    top = upper[0] + upper[1] / 2

    _flow_box(ax, "data", 0.02, main[0], 1.05, main[1],
              "History inputs $\\mathbf{x}_\\tau^i$\n7 channels, $P$ steps,\n$N$ sensors")
    _flow_box(ax, "process", 1.45, main[0], 0.85, main[1], "Gated input\nprojection $\\mathbf{p}_\\tau^i$")
    _flow_box(ax, "process", 2.62, main[0], 0.80, main[1], "Shared GRU\nencoder")
    _flow_box(ax, "process", 3.74, main[0], 0.90, main[1], "Residual graph\nlayers")
    _flow_box(ax, "process", 4.96, main[0], 0.85, main[1], "Decoder with lead\nembedding $\\mathbf{e}_k$")
    _flow_box(ax, "data", 6.02, main[0], 1.02, main[1],
              "Forecasts $\\hat z_{t+k}^i$,\nlog scales $s_{t+k}^i$,\nleads $k=1$ to $H$")
    _flow_box(ax, "process", 1.05, upper[0], 1.15, upper[1],
              "Reliability score $r_\\tau^i$\nfrom availability and gap")
    _flow_box(ax, "process", 3.62, upper[0], 1.14, upper[1], "Supports reweighted by\nlatest reliability $r_t^j$")
    _flow_box(ax, "support", 5.05, 1.73, 1.25, 0.22, "Physical support $\\mathbf{A}^{\\mathrm{p}}$")
    _flow_box(ax, "support", 5.05, 1.47, 1.25, 0.22, "Adaptive support $\\mathbf{A}^{\\mathrm{a}}$")
    _flow_box(ax, "training", 3.59, lower[0], 1.20, lower[1], "History reconstruction\n(training only)")
    _flow_box(ax, "data", 4.88, lower[0], 1.01, lower[1], "Calendar features of\ntarget steps $\\mathbf{c}_{t+k}$")

    skew = 0.18 * main[1] / 2
    _flow_arrow(ax, (1.07 - skew, mid), (1.45, mid))
    _flow_arrow(ax, (2.30, mid), (2.62, mid))
    _flow_arrow(ax, (3.42, mid), (3.74, mid), label="$\\mathbf{h}^i$")
    _flow_arrow(ax, (4.64, mid), (4.96, mid))
    _flow_arrow(ax, (5.81, mid), (6.02 + skew, mid))
    _flow_arrow(ax, (0.55, main[0] + main[1]), (0.55, top), (1.05, top))
    _flow_arrow(ax, (1.90, upper[0]), (1.90, main[0] + main[1]))
    _flow_arrow(ax, (2.20, top), (3.62, top))
    _flow_arrow(ax, (4.19, upper[0]), (4.19, main[0] + main[1]))
    _flow_arrow(ax, (5.05, 1.84), (4.76, 1.84))
    _flow_arrow(ax, (5.05, 1.58), (4.76, 1.58))
    _flow_arrow(ax, (4.19, main[0]), (4.19, lower[0] + lower[1]))
    _flow_arrow(ax, (5.385, lower[0] + lower[1]), (5.385, main[0]))

    ax.set_xlim(0.0, width)
    ax.set_ylim(0.0, height)
    save(fig, out, "architecture")
    return True


FIGURES = (architecture, mae_conditions, differences, horizon, persistent, failed_sensors, degradation, ablation,
           efficiency, scale_calibration, reliability_trace)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, required=True, help="folder written by sensordrop.results")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    data = Data(args.results)
    (args.out / "preview").mkdir(parents=True, exist_ok=True)
    drawn, skipped = [], []
    with plt.rc_context(STYLE):
        for figure in FIGURES:
            (drawn if figure(data, args.out) else skipped).append(figure.__name__)
    (args.out / "figures.json").write_text(json.dumps({"drawn": drawn, "skipped": skipped}, indent=1))
    print(f"{len(drawn)} figures written to {args.out}; skipped: {', '.join(skipped) or 'none'}")


if __name__ == "__main__":
    main()
