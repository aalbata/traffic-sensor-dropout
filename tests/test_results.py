"""Checks of the results, table, fill and figure scripts on a synthetic runs folder with known error sums.

Blocks A (PEMS-BAY) and D (METR-LA) of the plan are written with three training
seeds and five mask draws, as in the study; the other blocks are absent. The
error of every pass is built from a known MAE: FAR-GF-RC has a clearly lower MAE
than every other model under IID dropout, a lower mean MAE that varies over seeds
under TT failure, and a higher MAE than Graph WaveNet under GC failure.
"""
from __future__ import annotations

import csv
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sensordrop import config, figures, fill, plan, results, tables  # noqa: E402
from sensordrop.evaluate import ErrorSums  # noqa: E402
from sensordrop.results import Results, slug  # noqa: E402
from sensordrop.score import outage_passes, standard_passes  # noqa: E402

NODES = 4
LEAD_FACTORS = 0.8 + 0.4 * np.arange(12) / 11
MODELS = ("far-gf-rc", "graph-wavenet", "fill-gwn", "ms-gru", "dcrnn")
# MAE of each model minus that of FAR-GF-RC, per family.
OFFSETS = {
    "clean": {"graph-wavenet": 0.05, "fill-gwn": 0.06, "ms-gru": 0.20},
    "iid": {"graph-wavenet": 0.20, "fill-gwn": 0.30, "ms-gru": 0.40},
    "tt": {"graph-wavenet": 0.02, "fill-gwn": 0.03, "ms-gru": 0.30},
    "gc": {"graph-wavenet": -0.10, "fill-gwn": 0.05, "ms-gru": 0.30},
    "persistent": {"graph-wavenet": 0.10, "fill-gwn": 0.12, "ms-gru": 0.25},
}
FAMILY_BASE = {"clean": 2.0, "iid": 2.1, "tt": 2.4, "gc": 2.2, "persistent": 2.3}
SEED_SHIFT = {17: -0.05, 29: 0.0, 43: 0.05}


def true_mae(model: str, seed: int, draw_index: int, pass_index: int, family: str) -> float:
    """Known MAE of one pass: family level, model offset, a draw effect shared by all models, small noise."""
    value = FAMILY_BASE[family] + 0.01 * pass_index + 0.01 * draw_index
    if model != "far-gf-rc":
        value += OFFSETS[family][model]
        if family == "tt":
            value += SEED_SHIFT[seed]
    noise = 1e-4 * math.sin(seed + 7 * draw_index + 13 * MODELS.index(model) + 3 * pass_index)
    return value + noise


def write_sums(path: Path, mae: float, grouped: bool, squares: bool) -> None:
    """One file of error sums; without squares it has the fields of the files that hold no squared errors per group."""
    count = np.ones((12, NODES))
    abs_error = mae * LEAD_FACTORS[:, None] * count
    group_count = np.ones((3, 12)) if grouped else np.zeros((3, 12))
    group_abs = np.array([1.5, 1.1, 0.9])[:, None] * mae * group_count
    group_sq = (np.array([1.2, 1.3, 1.4])[:, None] * group_abs) ** 2 if squares else None
    ErrorSums(abs_error, (1.5 * abs_error) ** 2, abs_error / 60.0, 60.0 * count, count, group_abs,
              group_count, group_sq).save(path)


def write_training(run_dir: Path, extended: bool) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    epochs = 45 if extended else 30
    meta = {"epochs": 30, "parameters": 1000}
    if extended:
        meta["extended_epochs"] = 45
    (run_dir / "run.json").write_text(json.dumps(meta))
    (run_dir / "done.json").write_text(json.dumps({"epoch": epochs, "best_epoch": epochs - 2, "best": 1.5,
                                                   "best_alt_epoch": epochs - 1}))
    with open(run_dir / "log.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["epoch", "selection_mae", "epoch_seconds"])
        for e in range(1, epochs + 1):
            falling = 2.0 - 0.01 * min(e, 30) if extended else 2.0 - 0.01 * min(e, 20)
            writer.writerow([e, falling, 100.0])


def build(runs_dir: Path) -> dict:
    """The synthetic runs folder; returns the known MAE per (network, run, checkpoint, pass, seed, draw)."""
    known = {}
    jobs = plan.jobs()
    for job in jobs:
        if not isinstance(job, plan.ScoreJob) or job.block not in ("A", "D"):
            continue
        conds = config.conditions(config.DATASETS[job.network]["nodes"])
        draws = config.TEST_PROTOCOL_SEEDS[:job.draws]
        main = standard_passes(conds, draws) + outage_passes(results.outages.LEVELS,
                                                             config.TEST_PROTOCOL_SEEDS[:job.outage_draws])
        alt = standard_passes(conds, draws)
        alt_dirs = {j.run_dir(runs_dir) for j in job.alt_runs}
        for train in job.runs:
            run_dir = train.run_dir(runs_dir)
            write_training(run_dir, extended=train.model == "graph-wavenet" and train.seed == 17
                           and train.network == "pems-bay")
            for checkpoint, passes in (("best", main), ("best_alt", alt)):
                if checkpoint == "best_alt" and run_dir not in alt_dirs:
                    continue
                folder = run_dir / "test" / checkpoint
                folder.mkdir(parents=True, exist_ok=True)
                names = [slug(p.condition.name if p.condition else p.level.name) for p in passes]
                order = list(dict.fromkeys(names))
                for p, name in zip(passes, names):
                    family = p.condition.family if p.condition else "persistent"
                    draw_index = draws.index(p.seed) if p.seed in draws else 0
                    mae = true_mae(train.model, train.seed, draw_index, order.index(name), family)
                    if checkpoint == "best_alt":
                        mae += 0.003
                    write_sums(folder / f"{p.stem}.npz", mae, family in ("tt", "gc", "clean", "persistent"),
                               family in ("tt", "gc") and checkpoint == "best")
                    known[(train.network, train.model, checkpoint, name, train.seed, p.seed)] = mae
    queue = runs_dir / "queue"
    queue.mkdir(parents=True, exist_ok=True)
    with open(queue / "queue_log.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["job", "block", "name", "start_utc", "end_utc", "seconds", "exit_code"])
        writer.writerow([1, "A", "train pems-bay/far-gf-rc seed 17", "", "", 1800.0, 0])
        writer.writerow([2, "A", "train pems-bay/graph-wavenet seed 17", "", "", 3600.0, 0])
        writer.writerow([3, "A", "train pems-bay/graph-wavenet seed 17, continued to epoch 45", "", "", 1800.0, 0])
    return known


def read(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_results_tables_fill_and_figures():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        runs_dir, out = tmp / "runs", tmp / "results"
        known = build(runs_dir)

        try:
            Results(runs_dir, "calibration", check=False).collect()
            raise AssertionError("a plan that scores the test windows must not be read as calibration windows")
        except ValueError:
            pass

        results.main(["--runs-dir", str(runs_dir), "--out", str(out), "--partition", "test"])
        status = json.loads((out / "status.json").read_text())
        assert status["blocks_included"] == ["A", "D"], status
        assert sorted(status["blocks_excluded"]) == ["B", "C", "F"], status
        assert status["holm_family_sizes"] == {"confirmatory metr-la": 10, "confirmatory pems-bay": 20}, status

        # summary: mean over seeds of the mean over draws, with the sample standard deviation over seeds
        summary = {(r["network"], r["run"], r["checkpoint"], r["pass"]): r for r in read(out / "summary.csv")}
        for network, model, key in (("pems-bay", "graph-wavenet", "iid-30"), ("metr-la", "far-gf-rc", "tt-75-12"),
                                    ("pems-bay", "ms-gru", "clean"), ("pems-bay", "fill-gwn", "persistent-10")):
            per_seed = [np.mean([v for (n, m, c, k, s, _), v in known.items()
                                 if (n, m, c, k, s) == (network, model, "best", key, seed)]) for seed in (17, 29, 43)]
            row = summary[(network, model, "best", key)]
            assert math.isclose(float(row["mae_mean"]), np.mean(per_seed), rel_tol=1e-12), (key, row["mae_mean"])
            assert math.isclose(float(row["mae_sd"]), np.std(per_seed, ddof=1), rel_tol=1e-9, abs_tol=1e-15)
            assert row["seeds"] == "3" and row["draws"] == ("1" if key == "clean" else "5"), row
            assert math.isclose(float(row["mae_lead12_mean"]), LEAD_FACTORS[11] * np.mean(per_seed), rel_tol=1e-12)
            rmse = float(row["rmse_mean"])
            assert math.isclose(rmse, 1.5 * np.sqrt(np.mean(LEAD_FACTORS ** 2)) * np.mean(per_seed), rel_tol=1e-3)
            assert math.isclose(float(row["mape_mean"]), 100.0 * np.mean(per_seed) / 60.0, rel_tol=1e-12)
        row = summary[("pems-bay", "far-gf-rc", "best", "gc-16")]
        assert math.isclose(float(row["mae_group0_mean"]), 1.5 * float(row["mae_mean"]), rel_tol=1e-12)
        assert summary[("pems-bay", "far-gf-rc", "best", "iid-10")]["mae_group0_mean"] == "nan"

        # RMSE per sensor group: main runs under TT and GC failure with their selected checkpoint, no other pass
        for g, factor in enumerate((1.2, 1.3, 1.4)):
            for key in (("metr-la", "ms-gru", "best", "tt-25-3"), ("pems-bay", "far-gf-rc", "best", "gc-16")):
                for part, tolerance in (("mean", 1e-12), ("sd", 1e-9)):
                    expected = factor * float(summary[key][f"mae_group{g}_{part}"])
                    assert math.isclose(float(summary[key][f"rmse_group{g}_{part}"]), expected, rel_tol=tolerance), key
            for key in (("best", "clean"), ("best", "iid-10"), ("best", "persistent-10"), ("best_alt", "gc-16")):
                assert summary[("pems-bay", "far-gf-rc", *key)][f"rmse_group{g}_mean"] == "nan", key

        # comparisons: other minus reference, Holm within the confirmatory families
        comparisons = read(out / "comparisons.csv")
        confirm = {(r["network"], r["other"], r["pass"]): r for r in comparisons if r["kind"] == "confirmatory"}
        assert len(confirm) == 30 and all(r["holm_size"] == ("20" if r["network"] == "pems-bay" else "10")
                                          for r in confirm.values())
        r = confirm[("pems-bay", "graph-wavenet", "iid-30")]
        assert abs(float(r["mean"]) - 0.20) < 1e-3 and float(r["p_holm"]) < 0.05, r
        assert float(r["share_reference_better"]) == 1.0 and float(r["low"]) > 0.0, r
        r = confirm[("pems-bay", "graph-wavenet", "tt-50-6")]
        assert abs(float(r["mean"]) - 0.02) < 1e-3 and float(r["p_holm"]) > 0.05, r
        assert float(r["var_seed"]) > 100 * float(r["var_draw"]), r
        r = confirm[("pems-bay", "graph-wavenet", "gc-8")]
        assert abs(float(r["mean"]) + 0.10) < 1e-3 and float(r["high"]) < 0.0, r
        clean = confirm[("pems-bay", "fill-gwn", "clean")]
        assert clean["draws"] == "1" and clean["variance_source"] == "seeds" and clean["var_draw"] == "", clean
        kinds = {r["kind"] for r in comparisons}
        assert kinds == {"confirmatory", "descriptive", "persistent", "checkpoint"}, kinds
        alt = [r for r in comparisons if r["kind"] == "checkpoint" and r["reference"] == r["other"]
               and r["pass"] == "iid-10"]
        assert len(alt) == 2 and all(abs(float(r["mean"]) - 0.003) < 1e-9 for r in alt), alt
        assert all(r["holm_family"] == "" for r in comparisons if r["kind"] != "confirmatory")

        # recommendation rule
        rec = {(r["network"], r["family"]): r for r in read(out / "recommendation.csv")}
        for network in ("pems-bay", "metr-la"):
            assert rec[(network, "iid")]["outcome"] == "recommended", rec[(network, "iid")]
            assert rec[(network, "tt")]["outcome"].startswith("lowest mean MAE in every condition, not established")
            assert rec[(network, "gc")]["outcome"] == "not the lowest mean MAE in every condition"
            assert rec[(network, "gc")]["lowest_family_average"] == "graph-wavenet"
            assert rec[(network, "gc")]["graph_baselines_lower_in_every_condition"] == "graph-wavenet"
            assert rec[(network, "tt")]["graph_baselines_not_significantly_worse_in_every_condition"] != ""
        assert len(rec[("pems-bay", "iid")]["conditions_established"].split(";")) == 3

        # training runs and queue hours
        training = {(r["network"], r["run"], r["seed"]): r for r in read(out / "training.csv")}
        gwn = training[("pems-bay", "graph-wavenet", "17")]
        assert gwn["continued_to"] == "45" and gwn["epochs_trained"] == "45" and gwn["budget_still_falling"] == "True"
        assert gwn["continued_still_falling"] == "False" and math.isclose(float(gwn["queue_hours"]), 1.5)
        far = training[("pems-bay", "far-gf-rc", "17")]
        assert far["continued_to"] == "" and far["budget_still_falling"] == "False", far
        assert training[("pems-bay", "far-gf-rc__no-physical", "17")]["status"] == "not started"
        values = json.loads((out / "values.json").read_text())
        assert math.isclose(values["gpu_hours.total"], 2.0) and values["training.runs_continued"] == 1
        assert values["rec.pems-bay.iid.outcome"] == "recommended"
        key = "cmp.confirmatory.pems-bay.graph-wavenet-vs-far-gf-rc.iid-30.mean"
        assert math.isclose(values[key], float(confirm[("pems-bay", "graph-wavenet", "iid-30")]["mean"]))

        # tables
        tables.main(["--results", str(out), "--out", str(tmp / "tables")])
        listing = json.loads((tmp / "tables" / "tables.json").read_text())
        assert {"mae_pems-bay", "confirmatory_pems-bay", "confirmatory_metr-la", "checkpoint_pems-bay",
                "training", "recommendation"} <= set(listing["written"]), listing
        assert {"ablation", "held_out", "efficiency", "checkpoint_metr-la", "scale", "reliability_history",
                "reliability_latest", "conditions"} <= set(listing["skipped"]), listing
        assert "curriculum" in listing["written"], listing
        curriculum_lines = (tmp / "tables" / "curriculum.tex").read_text(encoding="utf-8").splitlines()
        assert r"Clean & $1.00$ & $0.20$ & $0.00$" in next(t for t in curriculum_lines if t.startswith("Clean &"))
        assert any(t.startswith("GC-8 (GC-5) &") for t in curriculum_lines), curriculum_lines
        (out / "design.json").write_text(json.dumps({"natural_share": 0.0175}))
        tables.main(["--results", str(out), "--out", str(tmp / "tables")])
        conditions_lines = (tmp / "tables" / "conditions.tex").read_text(encoding="utf-8").splitlines()
        for expected in (r"TT-25/3 & last 3 steps of 25\% of sensors & $6.23$ & $6.28$ \\",
                         r"TT-75/12 & all 12 steps of 75\% of sensors & $75.08$ & $74.88$ \\",
                         r"GC-8 (GC-5) & all steps, cluster of 8 (5) & $2.46$ & $2.42$ \\",
                         r"Persistent-nat & outages, natural share & \multicolumn{2}{c}{$1.75$} \\",
                         r"Persistent-30 & outages, 30\% of time & \multicolumn{2}{c}{$30.00$} \\"):
            assert expected in conditions_lines, (expected, conditions_lines)
        (out / "design.json").unlink()
        text = (tmp / "tables" / "confirmatory_pems-bay.tex").read_text(encoding="utf-8")
        line = next(t for t in text.splitlines() if t.startswith("IID-30 &"))
        assert line.count("$<0.001$") == 2 and "$0.200$" in line, line
        assert "20 comparisons" in text or "twenty comparisons" in text, text[-400:]
        mae_table = (tmp / "tables" / "mae_pems-bay.tex").read_text(encoding="utf-8")
        gc_line = next(t for t in mae_table.splitlines() if t.startswith("GC-8 &"))
        assert gc_line.count(r"\underline") == 1 and gc_line.split(" & ")[2].startswith(r"$\underline"), gc_line
        assert r"\textbf" not in mae_table and "<<" not in mae_table
        groups = (tmp / "tables" / "groups_pems-bay.tex").read_text(encoding="utf-8").splitlines()
        row = summary[("pems-bay", "far-gf-rc", "best", "gc-8")]
        shown = [f"{float(row[f'{m}_group{g}_mean']):.3f}" for m in ("mae", "rmse") for g in range(3)]
        cells = next(t for t in groups if t.startswith("GC-8 & FAR-GF-RC &")).split(" & ")
        assert [c.strip("$").split(r"\pm")[0] for c in cells[2:8]] == shown, cells
        cells = next(t for t in groups if t.startswith("TT-25/3 & FAR-GF-RC &")).split(" & ")
        assert len(cells) == 9 and cells[3] == cells[6] == "" and "n/a" not in " ".join(groups), cells

        # a main run without squared errors per group is reported, not left out
        path = runs_dir / "pems-bay" / "far-gf-rc" / "seed17" / "test" / "best" / "gc-8__20261201.npz"
        write_sums(path, 2.0, True, False)
        try:
            Results(runs_dir, "test", check=False).collect()
            raise AssertionError("a main run under GC failure without squared errors per group must be reported")
        except ValueError as error:
            assert path.name in str(error), error

        # fill
        template = tmp / "template.tex"
        template.write_text("<<rec.pems-bay.gc.lowest|label>> was lower by "
                            "<<cmp.confirmatory.pems-bay.graph-wavenet-vs-far-gf-rc.gc-8.mean|abs:.2f>> mph "
                            "(<<cmp.confirmatory.pems-bay.graph-wavenet-vs-far-gf-rc.gc-8.share_reference_better"
                            "|pct:.0f>>\\% of draws favor FAR-GF-RC).", encoding="utf-8")
        fill.main(["--values", str(out / "values.json"), "--out", str(tmp / "filled"), str(template)])
        assert (tmp / "filled" / "template.tex").read_text(encoding="utf-8") == \
            "Graph WaveNet was lower by 0.10 mph (0\\% of draws favor FAR-GF-RC)."

        # figures
        figures.main(["--results", str(out), "--out", str(tmp / "figures")])
        drawn = json.loads((tmp / "figures" / "figures.json").read_text())
        assert drawn["skipped"] == ["ablation", "efficiency", "scale_calibration", "reliability_trace"], drawn
        for name in drawn["drawn"]:
            pdf = (tmp / "figures" / f"{name}.pdf").read_bytes()
            assert pdf.startswith(b"%PDF") and b"CreationDate" not in pdf, name
            assert (tmp / "figures" / "preview" / f"{name}.png").exists()


if __name__ == "__main__":
    for fn_name, fn in list(globals().items()):
        if fn_name.startswith("test_") and callable(fn):
            fn()
            print(f"passed {fn_name}")
