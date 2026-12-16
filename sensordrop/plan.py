"""The experiments of the study as an ordered list of jobs.

Blocks, in queue order; each block is scored right after its training, so every
finished block is complete if the queue has to stop early:
  A  PEMS-BAY main comparison: FAR-GF-RC, Graph WaveNet, the causal fill followed
     by Graph WaveNet, and MS-GRU, three seeds; scored on the clean history, nine
     conditions with five mask draws and three persistent-outage levels with five
     draws; best_alt.pt also scored for FAR-GF-RC and Graph WaveNet.
  D  METR-LA: FAR-GF-RC, MS-GRU and Graph WaveNet, three seeds, five draws and the
     persistent outages.
  E  Efficiency measurements (sensordrop.efficiency), three rounds in rotating
     model order, started from a cooled GPU.
  B  PEMS-BAY ablations: nine FAR-GF-RC variants, three seeds, five draws.
  C  Held-out failure conditions: FAR-GF-RC trained without TT, without GC and on
     the lowest severities only, three seeds, five draws.
  F  DCRNN on PEMS-BAY, three seeds, scored like block A.
Seed 17 of FAR-GF-RC and of Graph WaveNet on PEMS-BAY are trained first. Every
run trains for the budget of 30 epochs; a run whose selection MAE is still
falling at the end of the budget is continued to 45 epochs (sensordrop.budget).
With train_first=True every model is trained before any test-set scoring begins.

check=True gives a pipeline check of every job type: one seed, 20 minibatches
per epoch, scoring of the calibration windows (never the test windows) with two
mask draws and one outage draw, and short efficiency measurements.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

from . import budget, config, outages
from .score import outage_passes, standard_passes
from .train import run_directory

SEEDS = config.TRAINING_SEEDS[:3]
HELD_OUT_SEEDS = SEEDS
MAIN_DRAWS = 5
SECONDARY_DRAWS = 5
OUTAGE_DRAWS = 5
BAY_MODELS = ("far-gf-rc", "graph-wavenet", "fill-gwn", "ms-gru")
LATE_BAY_MODELS = ("dcrnn",)
LA_MODELS = ("far-gf-rc", "ms-gru", "graph-wavenet")
BLOCK_ORDER = ("A", "D", "E", "B", "C", "F")
ALT_MODELS = ("far-gf-rc", "graph-wavenet")
FIRST_RUNS = ("far-gf-rc", "graph-wavenet")

# Ablation name: (curriculum, model options, loss-weight overrides).
ABLATIONS = {
    "no-physical": ("progressive", {"use_physical": False}, {}),
    "no-adaptive": ("progressive", {"use_adaptive": False}, {}),
    "gate-one": ("progressive", {"reliability_mode": "none"}, {}),
    "gate-mask": ("progressive", {"reliability_mode": "mask"}, {}),
    "no-failure-inputs": ("progressive", {"failure_inputs": False}, {}),
    "no-reconstruction": ("progressive", {}, {"rec": 0.0}),
    "no-heteroscedastic": ("progressive", {}, {"nll": 0.0}),
    "uniform-mixed": ("uniform-mixed", {}, {}),
    "fixed-middle": ("fixed-middle", {}, {}),
}
HELD_OUT = ("exclude-tt", "exclude-gc", "lowest-only")


def _json(value: dict) -> str:
    import json
    return json.dumps(value, sort_keys=True)


@dataclass
class TrainJob:
    block: str
    network: str
    model: str
    seed: int
    curriculum: str = "progressive"
    options: dict = field(default_factory=dict)
    loss_weights: dict = field(default_factory=dict)
    tag: str = ""
    limit_batches: int = 0
    epochs: int = config.EPOCHS

    @property
    def name(self) -> str:
        return f"train {self.run_name()} seed {self.seed}"

    def run_name(self) -> str:
        return run_directory(Path("."), self.network, self.model, self.curriculum, self.tag, self.seed).parent.as_posix()

    def run_dir(self, runs_dir: Path) -> Path:
        return run_directory(runs_dir, self.network, self.model, self.curriculum, self.tag, self.seed)

    def target_epochs(self, runs_dir: Path) -> int:
        """The epoch this run must reach: the budget, or 45 once the run has been or must be continued."""
        return budget.target_epochs(self.run_dir(runs_dir), self.epochs)

    def done(self, runs_dir: Path) -> bool:
        finished = budget.finished_epoch(self.run_dir(runs_dir))
        return finished > 0 and finished >= self.target_epochs(runs_dir)

    def command(self, data_dir: Path, runs_dir: Path, device: str, threads: int, epochs: int) -> list[str]:
        cmd = [sys.executable, "-m", "sensordrop.train", "--network", self.network, "--model", self.model,
               "--seeds", str(self.seed), "--data-dir", str(data_dir), "--runs-dir", str(runs_dir),
               "--epochs", str(epochs), "--curriculum", self.curriculum, "--device", device,
               "--threads", str(threads)]
        if self.options:
            cmd += ["--options", _json(self.options)]
        if self.loss_weights:
            cmd += ["--loss-weights", _json(self.loss_weights)]
        if self.tag:
            cmd += ["--tag", self.tag]
        if self.limit_batches:
            cmd += ["--limit-batches", str(self.limit_batches)]
        return cmd


@dataclass
class ScoreJob:
    block: str
    network: str
    runs: list[TrainJob]
    alt_runs: list[TrainJob]
    draws: int
    outage_draws: int
    partition: str = "test"

    @property
    def name(self) -> str:
        return f"score block {self.block} ({self.network}, {len(self.runs)} runs, {self.partition} windows)"

    def _expected(self, runs_dir: Path) -> list[Path]:
        conds = config.conditions(config.DATASETS[self.network]["nodes"])
        main = standard_passes(conds, config.TEST_PROTOCOL_SEEDS[:self.draws])
        main += outage_passes(outages.LEVELS, config.TEST_PROTOCOL_SEEDS[:self.outage_draws])
        alt = standard_passes(conds, config.TEST_PROTOCOL_SEEDS[:self.draws])
        folder = "test" if self.partition == "test" else f"check_{self.partition}"
        paths = [j.run_dir(runs_dir) / folder / "best" / f"{p.stem}.npz" for j in self.runs for p in main]
        paths += [j.run_dir(runs_dir) / folder / "best_alt" / f"{p.stem}.npz" for j in self.alt_runs for p in alt]
        return paths

    def done(self, runs_dir: Path) -> bool:
        return all(p.exists() for p in self._expected(runs_dir))

    def command(self, data_dir: Path, runs_dir: Path, device: str, threads: int, epochs: int) -> list[str]:
        cmd = [sys.executable, "-m", "sensordrop.score", "--network", self.network, "--data-dir", str(data_dir),
               "--draws", str(self.draws), "--outage-draws", str(self.outage_draws), "--device", device,
               "--threads", str(threads), "--partition", self.partition,
               "--runs", *[str(j.run_dir(runs_dir)) for j in self.runs]]
        if self.alt_runs:
            cmd += ["--alt-runs", *[str(j.run_dir(runs_dir)) for j in self.alt_runs]]
        return cmd


@dataclass
class EfficiencyJob:
    block: str = "E"
    network: str = "pems-bay"
    check: bool = False

    @property
    def name(self) -> str:
        return f"efficiency measurements ({self.network})"

    def output(self, runs_dir: Path) -> Path:
        return runs_dir / "efficiency" / f"{self.network}_rounds{'_check' if self.check else ''}.json"

    def done(self, runs_dir: Path) -> bool:
        return self.output(runs_dir).exists()

    def command(self, data_dir: Path, runs_dir: Path, device: str, threads: int, epochs: int) -> list[str]:
        cmd = [sys.executable, "-m", "sensordrop.efficiency", "--network", self.network, "--data-dir", str(data_dir),
               "--device", device, "--threads", str(threads), "--out", str(self.output(runs_dir))]
        if self.check:
            cmd += ["--steps", "3", "--repeats", "3", "--pause", "1", "--sizes", "50", "325", "--rounds", "2",
                    "--warmup", "0.2"]
        return cmd


def training_jobs(seeds: tuple[int, ...] = SEEDS, limit_batches: int = 0,
                  epochs: int = config.EPOCHS) -> dict[str, list[TrainJob]]:
    """Training jobs per block, in queue order."""
    lim = {"limit_batches": limit_batches, "epochs": epochs}
    a = [TrainJob("A", "pems-bay", m, seeds[0], **lim) for m in FIRST_RUNS]
    a += [TrainJob("A", "pems-bay", m, seeds[0], **lim) for m in BAY_MODELS if m not in FIRST_RUNS]
    a += [TrainJob("A", "pems-bay", m, s, **lim) for s in seeds[1:] for m in BAY_MODELS]
    b = []
    for s in seeds:
        for name, (curriculum, options, weights) in ABLATIONS.items():
            tag = "" if curriculum != "progressive" else name
            b.append(TrainJob("B", "pems-bay", "far-gf-rc", s, curriculum, dict(options), dict(weights), tag, **lim))
    c = [TrainJob("C", "pems-bay", "far-gf-rc", s, v, **lim) for s in seeds if s in HELD_OUT_SEEDS for v in HELD_OUT]
    d = [TrainJob("D", "metr-la", m, s, **lim) for s in seeds for m in LA_MODELS]
    f = [TrainJob("F", "pems-bay", m, s, **lim) for s in seeds for m in LATE_BAY_MODELS]
    return {"A": a, "B": b, "C": c, "D": d, "F": f}


def jobs(blocks: tuple[str, ...] = BLOCK_ORDER, train_first: bool = False, check: bool = False,
         epochs: int = config.EPOCHS) -> list:
    """All jobs of the chosen blocks in queue order (check=True: the pipeline check described above).

    epochs is the training budget of every run before any continuation.
    """
    unknown = set(blocks) - set(BLOCK_ORDER)
    if unknown:
        raise ValueError(f"unknown blocks {sorted(unknown)}; choose from {BLOCK_ORDER}")
    train = training_jobs(SEEDS[:1], 20, epochs) if check else training_jobs(epochs=epochs)
    main_draws, secondary_draws, outage_draws = (2, 2, 1) if check else (MAIN_DRAWS, SECONDARY_DRAWS, OUTAGE_DRAWS)
    partition = "calibration" if check else "test"
    scoring = {
        "A": ScoreJob("A", "pems-bay", train["A"], [j for j in train["A"] if j.model in ALT_MODELS], main_draws,
                      outage_draws, partition),
        "B": ScoreJob("B", "pems-bay", train["B"], [], secondary_draws, 0, partition),
        "C": ScoreJob("C", "pems-bay", train["C"], [], secondary_draws, 0, partition),
        "D": ScoreJob("D", "metr-la", train["D"], [], main_draws, outage_draws, partition),
        "F": ScoreJob("F", "pems-bay", train["F"], [], main_draws, outage_draws, partition),
    }
    chosen = [b for b in BLOCK_ORDER if b in blocks]
    order: list = []
    if train_first:
        order += [j for b in chosen if b != "E" for j in train[b]]
        order += [EfficiencyJob(check=check) if b == "E" else scoring[b] for b in chosen]
    else:
        for b in chosen:
            order += [EfficiencyJob(check=check)] if b == "E" else train[b] + [scoring[b]]
    return order
