"""Checks of the job list of the study and of the training-budget rule of the run queue."""
from __future__ import annotations

import csv
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sensordrop import plan  # noqa: E402
from sensordrop.run_queue import budget_check  # noqa: E402


def test_job_list():
    jobs = plan.jobs()
    train = [j for j in jobs if isinstance(j, plan.TrainJob)]
    score = [j for j in jobs if isinstance(j, plan.ScoreJob)]
    assert [len([j for j in train if j.block == b]) for b in "ABCDF"] == [12, 27, 9, 9, 3]
    assert len({j.run_dir(Path("runs")) for j in train}) == len(train), "two jobs share a run directory"
    assert [(j.model, j.seed) for j in train[:2]] == [("far-gf-rc", 17), ("graph-wavenet", 17)]
    assert [j.block for j in score] == ["A", "D", "B", "C", "F"]
    for s in score:
        trained = [j for j in train if j.block == s.block]
        assert jobs.index(s) > max(jobs.index(j) for j in trained), f"block {s.block} scored before its training"
        assert all(jobs.index(j) > jobs.index(s) for j in train if plan.BLOCK_ORDER.index(j.block)
                   > plan.BLOCK_ORDER.index(s.block)), f"a later block is trained before block {s.block} is scored"
    efficiency = [j for j in jobs if isinstance(j, plan.EfficiencyJob)]
    assert len(efficiency) == 1 and jobs.index(score[1]) < jobs.index(efficiency[0]) < jobs.index(score[2])
    a = score[0]
    assert a.draws == 5 and a.outage_draws == 5 and a.partition == "test"
    assert sorted({j.model for j in a.alt_runs}) == ["far-gf-rc", "graph-wavenet"] and len(a.alt_runs) == 6
    assert sorted({j.model for j in a.runs}) == ["far-gf-rc", "fill-gwn", "graph-wavenet", "ms-gru"]
    assert (score[1].network, score[1].draws, score[1].outage_draws) == ("metr-la", 5, 5)
    assert {(j.draws, j.outage_draws) for j in score[2:4]} == {(5, 0)}
    assert {j.seed for j in train if j.block == "C"} == {17, 29, 43}
    assert {(j.model, j.network) for j in train if j.block == "F"} == {("dcrnn", "pems-bay")}
    assert (score[4].draws, score[4].outage_draws, score[4].alt_runs) == (5, 5, [])
    b = [j for j in train if j.block == "B"]
    assert len({(j.curriculum, j.tag) for j in b}) == 9
    commands = [" ".join(j.command(Path("d"), Path("r"), "cuda", 2, 30)) for j in b]
    assert sum('"rec": 0.0' in c for c in commands) == 3 and sum('"failure_inputs": false' in c for c in commands) == 3
    first = plan.jobs(train_first=True)
    first_train = [j for j in first if isinstance(j, plan.TrainJob)]
    assert all(first.index(s) > first.index(first_train[-1]) for s in first if isinstance(s, plan.ScoreJob))
    check = plan.jobs(check=True)
    assert all(j.limit_batches == 20 and j.seed == 17 for j in check if isinstance(j, plan.TrainJob))
    assert all(j.partition == "calibration" for j in check if isinstance(j, plan.ScoreJob))


def test_budget_check():
    folder = Path(tempfile.mkdtemp(prefix="sensordrop_budget_"))
    for name, curve, expected in (("flat", [2.0 - 0.02 * min(e, 20) for e in range(30)], False),
                                  ("falling", [2.0 - 0.01 * e for e in range(30)], True),
                                  ("small", [2.0 - 0.02 * min(e, 20) - (0.004 if e >= 25 else 0) for e in range(30)],
                                   False)):
        path = folder / f"{name}.csv"
        with open(path, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["epoch", "selection_mae"])
            writer.writerows([[e + 1, v] for e, v in enumerate(curve)])
        falling, earlier, final = budget_check(path)
        assert falling is expected, (name, earlier, final)



def test_continuation_target_and_done():
    import json

    from sensordrop import budget
    assert budget.extended_epochs(30) == 45 and budget.extended_epochs(2) == 3
    assert budget.check_window(30) == 5 and budget.check_window(2) == 1
    with tempfile.TemporaryDirectory() as tmp:
        runs = Path(tmp)
        job = plan.TrainJob("A", "pems-bay", "graph-wavenet", 17)
        run = job.run_dir(runs)
        run.mkdir(parents=True)

        def write_log(folder, values):
            with open(folder / "log.csv", "w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["epoch", "selection_mae"])
                writer.writerows([e, v] for e, v in enumerate(values, 1))

        assert job.target_epochs(runs) == 30 and not job.done(runs)
        (run / "run.json").write_text(json.dumps({"epochs": 30}))
        levelled = [2.0 - 0.02 * e for e in range(1, 26)] + [1.5] * 5
        falling = [2.0 - 0.02 * e for e in range(1, 31)]
        write_log(run, levelled)
        (run / "done.json").write_text(json.dumps({"epoch": 30}))
        assert job.target_epochs(runs) == 30 and job.done(runs)
        write_log(run, falling)
        assert job.target_epochs(runs) == 45 and not job.done(runs)
        (run / "run.json").write_text(json.dumps({"epochs": 30, "extended_epochs": 45}))
        (run / "done.json").unlink()
        assert job.target_epochs(runs) == 45 and not job.done(runs)
        write_log(run, falling + [1.39] * 15)
        (run / "done.json").write_text(json.dumps({"epoch": 45}))
        assert job.target_epochs(runs) == 45 and job.done(runs)

        check_job = plan.TrainJob("A", "pems-bay", "far-gf-rc", 17, limit_batches=20, epochs=2)
        check_run = check_job.run_dir(runs)
        check_run.mkdir(parents=True)
        (check_run / "run.json").write_text(json.dumps({"epochs": 2}))
        write_log(check_run, [2.0, 1.9])
        (check_run / "done.json").write_text(json.dumps({"epoch": 2}))
        assert check_job.target_epochs(runs) == 3 and not check_job.done(runs)
    assert all(j.epochs == 30 for j in plan.jobs() if isinstance(j, plan.TrainJob))
    assert all(j.epochs == 2 for j in plan.jobs(check=True, epochs=2) if isinstance(j, plan.TrainJob))

if __name__ == "__main__":
    for fn_name, fn in list(globals().items()):
        if fn_name.startswith("test_") and callable(fn):
            fn()
            print(f"passed {fn_name}")
