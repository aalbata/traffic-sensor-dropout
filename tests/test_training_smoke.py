"""End-to-end check on a small synthetic network: file reading, training, selection, resume and evaluation."""
from __future__ import annotations

import csv
import json
import shutil
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sensordrop import config, data, masks, train  # noqa: E402
from sensordrop.evaluate import evaluate  # noqa: E402

STEPS, NODES = 4032, 24


def write_synthetic_dataset(folder: Path) -> None:
    """Write a speed file in pandas fixed HDF5 layout plus location and distance files."""
    series = data.synthetic_series(steps=STEPS, nodes=NODES, seed=3)
    with h5py.File(folder / "synthetic.h5", "w") as handle:
        group = handle.create_group("speed")
        ids = np.array([int(s) for s in series.sensor_ids], dtype=np.int64)
        group.create_dataset("axis0", data=ids)
        group.create_dataset("axis1", data=series.timestamps.astype("datetime64[ns]").astype(np.int64))
        group.create_dataset("block0_items", data=ids)
        group.create_dataset("block0_values", data=series.speed.astype(np.float64))
    with open(folder / "locations.csv", "w", encoding="utf-8") as handle:
        for sensor, lat, lon in zip(series.sensor_ids, series.latitude, series.longitude):
            handle.write(f"{sensor},{lat},{lon}\n")
    rng = np.random.default_rng(1)
    with open(folder / "distances.csv", "w", encoding="utf-8") as handle:
        handle.write("from,to,cost\n")
        for i, a in enumerate(series.sensor_ids):
            handle.write(f"{a},{a},0.0\n")
            for j in rng.choice(NODES, size=4, replace=False):
                if j != i:
                    handle.write(f"{a},{series.sensor_ids[j]},{rng.uniform(200, 4000):.1f}\n")


def main(device: str = "cuda" if torch.cuda.is_available() else "cpu") -> None:
    folder = Path(tempfile.mkdtemp(prefix="sensordrop_smoke_"))
    try:
        write_synthetic_dataset(folder)
        config.DATASETS["synthetic"] = {"h5_file": "synthetic.h5", "h5_key": "speed",
                                        "locations_file": "locations.csv", "distances_file": "distances.csv",
                                        "nodes": NODES, "steps": STEPS}
        ctx = train.Context("synthetic", folder)
        assert ctx.prepared.series.speed.shape == (STEPS, NODES)
        for model_name in ("far-gf-rc", "dcrnn"):
            run = train.train("synthetic", model_name, 17, folder, folder / "runs", epochs=2, device=device, ctx=ctx)
            rows = list(csv.DictReader(open(run / "log.csv")))
            assert len(rows) == 2 and all(np.isfinite(float(r["selection_mae"])) for r in rows), rows
            assert (run / "best.pt").exists() and (run / "best_alt.pt").exists()
            print(model_name, [(r["epoch"], round(float(r["selection_mae"]), 3)) for r in rows])

        # Continuation: the finished two-epoch run continued to epoch 3 keeps its first two log rows,
        # records the longer budget and trains epoch 3 with the condition probabilities of epoch 2.
        run = train.run_directory(folder / "runs", "synthetic", "far-gf-rc", "progressive", "", 17)
        before = list(csv.DictReader(open(run / "log.csv")))
        probability_calls = []
        original_probabilities = train.curriculum.probabilities

        def recording_probabilities(variant, epoch, total_epochs):
            probability_calls.append((variant, epoch, total_epochs))
            return original_probabilities(variant, epoch, total_epochs)

        train.curriculum.probabilities = recording_probabilities
        try:
            train.train("synthetic", "far-gf-rc", 17, folder, folder / "runs", epochs=3, device=device, ctx=ctx)
        finally:
            train.curriculum.probabilities = original_probabilities
        rows = list(csv.DictReader(open(run / "log.csv")))
        assert [int(r["epoch"]) for r in rows] == [1, 2, 3], rows
        assert rows[:2] == before, (rows[:2], before)
        assert probability_calls == [("progressive", 2, 2)], probability_calls
        info = json.loads((run / "run.json").read_text())
        assert info["epochs"] == 2 and info["extended_epochs"] == 3, info
        assert json.loads((run / "done.json").read_text())["epoch"] == 3
        stamp = (run / "log.csv").stat().st_mtime_ns
        train.train("synthetic", "far-gf-rc", 17, folder, folder / "runs", epochs=3, device=device, ctx=ctx)
        assert (run / "log.csv").stat().st_mtime_ns == stamp, "a run finished at its budget was trained again"

        # A continuation stopped during its first added epoch and resumed ends like an uninterrupted one.
        for tag in ("cont-stopped", "cont-straight"):
            train.train("synthetic", "far-gf-rc", 17, folder, folder / "runs", epochs=2, tag=tag, device=device,
                        ctx=ctx)
        scores_before_stop = train._selection_scores

        def stop_at_first_score(*args, **kwargs):
            raise KeyboardInterrupt

        train._selection_scores = stop_at_first_score
        try:
            train.train("synthetic", "far-gf-rc", 17, folder, folder / "runs", epochs=3, tag="cont-stopped",
                        device=device, ctx=ctx)
            raise AssertionError("the stop in the continuation did not occur")
        except KeyboardInterrupt:
            pass
        finally:
            train._selection_scores = scores_before_stop
        stopped = train.run_directory(folder / "runs", "synthetic", "far-gf-rc", "progressive", "cont-stopped", 17)
        assert not (stopped / "done.json").exists()
        assert json.loads((stopped / "run.json").read_text())["extended_epochs"] == 3
        resumed = train.train("synthetic", "far-gf-rc", 17, folder, folder / "runs", epochs=3, tag="cont-stopped",
                              device=device, ctx=ctx)
        straight = train.train("synthetic", "far-gf-rc", 17, folder, folder / "runs", epochs=3, tag="cont-straight",
                               device=device, ctx=ctx)
        columns = ("epoch", "loss", "forecast", "nll", "rec", "rel", "selection_mae", "selection_mae_with_clean")
        logs = [[tuple(r[c] for c in columns) for r in csv.DictReader(open(d / "log.csv"))] for d in (resumed, straight)]
        assert logs[0] == logs[1] and len(logs[0]) == 3, logs
        weights = [torch.load(d / "last.pt", map_location="cpu", weights_only=False)["model"] for d in (resumed, straight)]
        assert all(torch.equal(weights[0][k], weights[1][k]) for k in weights[0]), "weights differ after resume"
        print("continuation: resumed continuation matches the uninterrupted one")

        # Resume: a run stopped during its third epoch and resumed from last.pt must
        # end with the same log and weights as the same run trained without a stop.
        original_scores = train._selection_scores
        calls = {"n": 0}

        def stop_in_third_epoch(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 3:
                raise KeyboardInterrupt
            return original_scores(*args, **kwargs)

        train._selection_scores = stop_in_third_epoch
        try:
            train.train("synthetic", "far-gf-rc", 17, folder, folder / "runs", epochs=3, tag="stopped",
                        device=device, ctx=ctx)
            raise AssertionError("the stop in the third epoch did not occur")
        except KeyboardInterrupt:
            pass
        finally:
            train._selection_scores = original_scores
        resumed = train.train("synthetic", "far-gf-rc", 17, folder, folder / "runs", epochs=3, tag="stopped",
                              device=device, ctx=ctx)
        straight = train.train("synthetic", "far-gf-rc", 17, folder, folder / "runs", epochs=3, tag="straight",
                               device=device, ctx=ctx)
        columns = ("epoch", "loss", "forecast", "nll", "rec", "rel", "selection_mae", "selection_mae_with_clean")
        logs = [[tuple(r[c] for c in columns) for r in csv.DictReader(open(d / "log.csv"))] for d in (resumed, straight)]
        assert logs[0] == logs[1], logs
        weights = [torch.load(d / "last.pt", map_location="cpu", weights_only=False)["model"] for d in (resumed, straight)]
        assert all(torch.equal(weights[0][k], weights[1][k]) for k in weights[0]), "weights differ after resume"
        print("resume matches the uninterrupted run")

        # Evaluation on test windows for one condition and draw.
        from sensordrop.models import build_model
        model = build_model("far-gf-rc", NODES, ctx.physical, ctx.road, seed=17).to(device)
        model.load_state_dict(torch.load(run / "best.pt", map_location=device, weights_only=True))
        cond = ctx.conditions[9]
        origins = ctx.prepared.windows("test")
        keys = [masks.window_key(masks.DOMAIN_TEST, config.TEST_PROTOCOL_SEEDS[0], cond, int(t)) for t in origins]
        sums = evaluate(model, ctx.prepared, origins, cond, ctx.generator, keys, ctx.near, device=device)
        summary = sums.summary()
        assert summary["cells"] == int(ctx.prepared.native[origins[:, None] + np.arange(12)].sum())
        assert np.isclose(sums.group_count.sum(), sums.count.sum())
        print("test GC summary", summary)

        # Fill pipeline and an ablation with zero loss weights, then shared scoring with
        # persistent outages on the calibration windows, and resumption of scoring.
        from sensordrop import outages, score
        fill_run = train.train("synthetic", "fill-gwn", 17, folder, folder / "runs", epochs=1, device=device, ctx=ctx,
                               limit_batches=20)
        ablation = train.train("synthetic", "far-gf-rc", 17, folder, folder / "runs", epochs=1, device=device, ctx=ctx,
                               options={"failure_inputs": False}, loss_weights={"rec": 0.0}, tag="no-failure-inputs",
                               limit_batches=20)
        meta = json.loads((ablation / "run.json").read_text())
        assert meta["loss_weights"]["rec"] == 0.0 and meta["options"] == {"failure_inputs": False}
        assert float(next(csv.DictReader(open(ablation / "log.csv")))["rec"]) == 0.0
        ctx._outages = outages.OutageGenerator(np.array([3, 4, 9, 30]), 0.05, NODES)
        # On 24 sensors two cluster sizes round to the same value; keep one condition per name.
        distinct = list({c.name: c for c in reversed(ctx.conditions)}.values())[::-1]
        passes = (score.standard_passes(distinct, config.TEST_PROTOCOL_SEEDS[:2])
                  + score.outage_passes(draws=config.TEST_PROTOCOL_SEEDS[:1]))
        try:
            score.score_entries([score.Entry(run, "best.pt", score.standard_passes(ctx.conditions, (1,)))], ctx, device,
                                partition="calibration")
            raise AssertionError("passes with the same file name were accepted")
        except ValueError:
            pass
        entries = [score.Entry(r, "best.pt", passes) for r in (run, fill_run, ablation)]
        entries.append(score.Entry(run, "best_alt.pt", passes[:3]))
        score.score_entries(entries, ctx, device, partition="calibration", log=lambda m: None)
        for e in entries:
            files = list(e.out_dir("calibration").glob("*.npz"))
            assert len(files) == len(e.passes), (e.run_dir, e.checkpoint, len(files))
            assert not (e.run_dir / "test").exists(), "a pipeline check wrote test results"
            for name in ("clean__0.npz", "persistent-10__20261201.npz"):
                path = e.out_dir("calibration") / name
                if path.exists():
                    sums = score.ErrorSums.load(path)
                    assert np.isclose(sums.group_count.sum(), sums.count.sum()), name
        messages = []
        score.score_entries(entries, ctx, device, partition="calibration", log=messages.append)
        assert messages == [], "scoring repeated passes that were already saved"
        rows = score.summarize(entries[0].out_dir("calibration"))
        assert len(rows) == len(passes)
        print("fill pipeline, ablation and shared scoring with persistent outages passed")
        print("smoke test passed")
    finally:
        config.DATASETS.pop("synthetic", None)
        shutil.rmtree(folder, ignore_errors=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                        help="device for training and evaluation: cuda for the first GPU or cpu "
                        "(default: cuda when a GPU is available)")
    main(parser.parse_args().device)
