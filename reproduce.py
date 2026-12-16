"""Reproduce every table and figure of the paper and its supplement from the released files.

Three paths, from the fastest to the most complete:

  python reproduce.py
      Recomputes the results files, the LaTeX tables and the figures from the
      released error sums in runs/, repeats the simulation of the statistical
      comparison and compares every file with results/. Needs neither a GPU
      nor the benchmark files.

  python reproduce.py --from-checkpoints --data-dir data
      Scores the released checkpoints on the test windows again, repeats the
      evaluation of the predicted scale of FAR-GF-RC, recomputes the gap
      statistics of METR-LA and then continues as the fast path. Needs the
      benchmark files and a CUDA GPU.

  python reproduce.py --full --data-dir data
      Trains every run of the study from the benchmark files, scores it,
      measures time and memory, evaluates the predicted scale, recomputes the
      gap statistics and then continues as the fast path. Needs the benchmark
      files and a CUDA GPU.

The two GPU paths work in --work (default: work), resume after an interruption
when started again with the same command, and end with the same comparison as
the fast path. --dry-run prepares a GPU path and lists the GPU jobs still to run
without running them.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
RUNS = ROOT / "runs"
MARKER = ".written_by_reproduce"
TEXT_SUFFIXES = {".csv", ".json", ".tex", ".txt"}
RUN_RECORDS = ("run.json", "done.json", "log.csv", "best.pt", "best_alt.pt")


def relative(path: Path) -> str:
    """The path relative to the repository folder when it lies inside it, else the absolute path."""
    path = path.resolve()
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def run_module(*args: str) -> None:
    """Runs a module of the package in the repository folder; stops if it fails."""
    command = [sys.executable, "-m", *args]
    print("+ python -m " + " ".join(args), flush=True)
    if subprocess.run(command, cwd=ROOT).returncode != 0:
        sys.exit(f"stopped: python -m {args[0]} failed")


def fresh_folder(path: Path) -> None:
    """Creates an empty output folder; a folder of the same name is replaced only if this script wrote it."""
    if path.exists():
        if not (path / MARKER).exists():
            sys.exit(f"{path} exists and was not written by reproduce.py; move it or choose another folder")
        shutil.rmtree(path)
    path.mkdir(parents=True)
    (path / MARKER).write_text("output folder of reproduce.py\n", encoding="utf-8")


def analyse(runs: Path, out: Path, uncertainty: Path, design: Path) -> None:
    """Results files, tables and figures from a runs folder, with the given scale evaluation and gap statistics,
    and the simulation of the statistical comparison."""
    fresh_folder(out)
    shutil.copytree(uncertainty, out / "uncertainty")
    shutil.copyfile(design, out / "design.json")
    run_module("sensordrop.results", "--runs-dir", relative(runs), "--out", relative(out))
    run_module("sensordrop.tables", "--results", relative(out), "--out", relative(out / "tables"))
    run_module("sensordrop.figures", "--results", relative(out), "--out", relative(out / "figures"))
    run_module("sensordrop.simulation", "--out", relative(out / "simulation.txt"))


def same_content(a: Path, b: Path) -> tuple[bool, bool]:
    """(identical bytes, identical apart from line endings); the second applies to text files only."""
    x, y = a.read_bytes(), b.read_bytes()
    if x == y:
        return True, True
    if a.suffix in TEXT_SUFFIXES:
        return False, x.replace(b"\r\n", b"\n") == y.replace(b"\r\n", b"\n")
    return False, False


def compare(reproduced: Path, inputs: tuple[str, ...] = ()) -> int:
    """Compares the files of results/ with the reproduced folder and prints the outcome; returns the number of differences.

    Files under the names in inputs were copied from results/ as inputs and are not compared.
    """
    def listing(folder: Path) -> set[str]:
        names = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file() and p.name != MARKER}
        return {n for n in names if not any(n == i or n.startswith(i + "/") for i in inputs)}

    reference, new = listing(RESULTS), listing(reproduced)
    if inputs:
        print(f"\n{' and '.join(inputs)}: copied from results/ as inputs of the fast path, not compared")
    identical, line_endings, different = [], [], []
    for name in sorted(reference & new):
        same, same_text = same_content(RESULTS / name, reproduced / name)
        (identical if same else line_endings if same_text else different).append(name)
    missing, extra = sorted(reference - new), sorted(new - reference)
    print(f"Compared with results/: {len(identical)} of {len(reference)} files identical byte for byte, "
          f"{len(line_endings)} identical apart from line endings, {len(different)} different, "
          f"{len(missing)} not reproduced, {len(extra)} not in results/.")
    for label, names in (("different", different), ("not reproduced", missing), ("not in results/", extra)):
        for name in names:
            print(f"  {label}: {name}")
    return len(different) + len(missing) + len(extra)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_data(data_dir: Path) -> None:
    """Stops unless the six benchmark files are present with the released checksums."""
    problems = []
    for line in (ROOT / "data" / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, name = line.split(maxsplit=1)
        path = data_dir / name.strip()
        if not path.exists():
            problems.append(f"{name.strip()} not found")
        elif sha256(path) != digest:
            problems.append(f"{name.strip()} has a different checksum")
    if problems:
        sys.exit(f"benchmark files in {data_dir}: " + "; ".join(problems) + " (see README.md, Benchmark data)")
    print(f"benchmark files in {data_dir}: all six present with the released checksums")


def check_gpu() -> None:
    import torch
    if not torch.cuda.is_available():
        sys.exit("this path needs a CUDA GPU and a CUDA build of PyTorch (see README.md, Installation)")


def plan_jobs():
    sys.path.insert(0, str(ROOT))
    from sensordrop import config, plan
    return config, plan, plan.jobs(check=False, epochs=config.EPOCHS)


def scale_runs(plan, jobs, runs: Path) -> list[str]:
    """Run folders of the main FAR-GF-RC runs on PEMS-BAY, whose predicted scale the paper evaluates."""
    folders = [job.run_dir(runs) for job in jobs if isinstance(job, plan.TrainJob) and job.block == "A"
               and job.network == "pems-bay" and job.model == "far-gf-rc"]
    return [relative(f) for f in sorted(folders)]


def finish(plan, jobs, runs: Path, work: Path, data_dir: Path, dry_run: bool) -> None:
    """Evaluation of the predicted scale, gap statistics, results and the comparison, after the GPU jobs."""
    uncertainty = work / "uncertainty"
    if not dry_run and not all(job.done(runs) for job in jobs):
        sys.exit("some jobs of the plan are not finished; run the same command again to resume")
    if not (uncertainty / "status.json").exists():
        command = ["sensordrop.uncertainty", "--data-dir", relative(data_dir), "--runs", *scale_runs(plan, jobs, runs),
                   "--out", relative(uncertainty)]
        if dry_run:
            print("to run: python -m " + " ".join(command))
            return
        run_module(*command)
    if dry_run:
        return
    run_module("sensordrop.design", "--data-dir", relative(data_dir), "--out", relative(work))
    analyse(runs, work / "results", uncertainty, work / "design.json")


def from_checkpoints(data_dir: Path, work: Path, dry_run: bool) -> None:
    config, plan, jobs = plan_jobs()
    runs = work / "runs"
    copied = 0
    for job in jobs:
        if isinstance(job, plan.TrainJob):
            source, target = job.run_dir(RUNS), job.run_dir(runs)
            target.mkdir(parents=True, exist_ok=True)
            for name in RUN_RECORDS:
                if (source / name).exists() and not (target / name).exists():
                    shutil.copyfile(source / name, target / name)
                    copied += 1
    for name in ("efficiency/pems-bay_rounds.json", "queue/queue_log.csv"):
        if not (runs / name).exists():
            (runs / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(RUNS / name, runs / name)
            copied += 1
    print(f"{copied} run records and checkpoints copied to {relative(runs)}")
    for job in jobs:
        if isinstance(job, plan.ScoreJob) and not job.done(runs):
            command = job.command(Path(relative(data_dir)), Path(relative(runs)), "cuda", 2, config.EPOCHS)
            if dry_run:
                print("to run: python -m " + " ".join(command[2:]))
                continue
            print("+ python -m " + " ".join(command[2:]), flush=True)
            if subprocess.run(command, cwd=ROOT).returncode != 0:
                sys.exit(f"stopped: {job.name} failed")
    finish(plan, jobs, runs, work, data_dir, dry_run)


def full(data_dir: Path, work: Path, dry_run: bool) -> None:
    config, plan, jobs = plan_jobs()
    runs = work / "runs"
    command = ["sensordrop.run_queue", "--data-dir", relative(data_dir), "--runs-dir", relative(runs)]
    if dry_run:
        run_module(*command, "--dry-run")
    else:
        run_module(*command)
    finish(plan, jobs, runs, work, data_dir, dry_run)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    path = parser.add_mutually_exclusive_group()
    path.add_argument("--from-checkpoints", action="store_true", help="score the released checkpoints again (GPU)")
    path.add_argument("--full", action="store_true", help="train, score and measure every run again (GPU)")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data", help="folder with the six benchmark files "
                        "(default: data)")
    parser.add_argument("--work", type=Path, default=ROOT / "work", help="working folder of the GPU paths "
                        "(default: work)")
    parser.add_argument("--out", type=Path, default=ROOT / "reproduced", help="output folder of the fast path "
                        "(default: reproduced)")
    parser.add_argument("--dry-run", action="store_true", help="prepare a GPU path and list its jobs, run nothing")
    args = parser.parse_args()
    data_dir, work, out = (Path(os.path.abspath(p)) for p in (args.data_dir, args.work, args.out))
    if not (args.from_checkpoints or args.full):
        analyse(RUNS, out, RESULTS / "uncertainty", RESULTS / "design.json")
        sys.exit(1 if compare(out, inputs=("uncertainty", "design.json")) else 0)
    check_data(data_dir)
    if not args.dry_run:
        check_gpu()
    (from_checkpoints if args.from_checkpoints else full)(data_dir, work, args.dry_run)
    if not args.dry_run:
        compare(work / "results")
        print("Files that record run times or the location of the runs (status.json of the results and of the "
              "scale evaluation) differ from results/ by design; with --full the timings and the trained models "
              "can differ as well.")


if __name__ == "__main__":
    main()
