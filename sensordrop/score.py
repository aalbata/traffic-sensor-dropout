"""Test-set scoring of trained runs under every condition, mask draw and persistent-outage draw.

All checkpoints given in one call are loaded once and scored together: each
test input is built once per pass and given to every checkpoint, and the error
sums are accumulated on the GPU when one is used. A pass is the clean history
(once), one controlled condition under one test protocol seed, or one
persistent-outage level under one protocol seed. Error sums are saved per
checkpoint and pass as run_dir/test/<checkpoint>/<pass>__<seed>.npz, so scoring
resumes where it stopped, and a summary table is written from the saved sums.

--partition calibration scores the calibration windows instead, into
run_dir/check_calibration/, for pipeline checks that must not touch the test set.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from . import config, masks, outages
from .config import Condition
from .evaluate import ErrorSums, evaluate_many, group_rule, window_removals
from .models import build_model
from .train import Context


def _slug(name: str) -> str:
    return name.lower().replace("/", "-")


@dataclass(frozen=True)
class ScorePass:
    """One pass over the windows: a window-level condition or an outage level, under one protocol seed."""

    condition: Condition | None
    level: outages.OutageLevel | None
    seed: int

    @property
    def stem(self) -> str:
        name = self.condition.name if self.condition is not None else self.level.name
        return f"{_slug(name)}__{self.seed}"


def standard_passes(conditions: list[Condition], draws: tuple[int, ...]) -> list[ScorePass]:
    """Clean history once and every controlled condition under each test protocol seed."""
    passes = []
    for cond in conditions:
        seeds = (0,) if cond.family == "clean" else draws
        passes.extend(ScorePass(cond, None, s) for s in seeds)
    return passes


def outage_passes(levels=outages.LEVELS, draws: tuple[int, ...] = ()) -> list[ScorePass]:
    return [ScorePass(None, level, s) for level in levels for s in draws]


@dataclass
class Entry:
    """One checkpoint of one run and the passes it is scored on."""

    run_dir: Path
    checkpoint: str
    passes: list[ScorePass]

    def out_dir(self, partition: str) -> Path:
        folder = "test" if partition == "test" else f"check_{partition}"
        return self.run_dir / folder / self.checkpoint.removesuffix(".pt")

    def path(self, partition: str, p: ScorePass) -> Path:
        return self.out_dir(partition) / f"{p.stem}.npz"


def load_model(entry: Entry, ctx: Context, device: str):
    meta = json.loads((entry.run_dir / "run.json").read_text())
    if meta["network"] != ctx.network:
        raise ValueError(f"{entry.run_dir} was trained on {meta['network']}, not {ctx.network}")
    model = build_model(meta["model"], ctx.prepared.num_nodes, ctx.physical, ctx.road, seed=meta["seed"],
                        **meta.get("options", {})).to(device)
    model.load_state_dict(torch.load(entry.run_dir / entry.checkpoint, map_location=device, weights_only=True))
    model.eval()
    return model


def score_entries(entries: list[Entry], ctx: Context, device: str = "cpu", batch_size: int = 64,
                  partition: str = "test", log=print) -> None:
    """Score every entry on its passes, skipping passes whose sums are already saved."""
    origins = ctx.prepared.windows(partition)
    for entry in entries:
        stems = [p.stem for p in entry.passes]
        if len(set(stems)) != len(stems):
            raise ValueError(f"{entry.run_dir}: two passes share a file name; condition names must be distinct")
        entry.out_dir(partition).mkdir(parents=True, exist_ok=True)
    models = {}
    order = []
    for entry in entries:
        for p in entry.passes:
            if p not in order:
                order.append(p)
    for p in order:
        pending = [e for e in entries if p in e.passes and not e.path(partition, p).exists()]
        if not pending:
            continue
        started = time.time()
        for e in pending:
            key = (e.run_dir, e.checkpoint)
            if key not in models:
                models[key] = load_model(e, ctx, device)
        gap_before = None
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
        results = evaluate_many([models[(e.run_dir, e.checkpoint)] for e in pending], ctx.prepared, origins, source, rule,
                                cond, ctx.near, batch_size, device, gap_before=gap_before)
        for e, sums in zip(pending, results):
            tmp = e.path(partition, p).with_suffix(".tmp.npz")
            sums.save(tmp)
            tmp.replace(e.path(partition, p))
        log(f"pass {p.stem}: {len(pending)} checkpoints, {time.time() - started:.1f} s")


def summarize(out_dir: Path) -> list[dict]:
    """One row per saved pass with MAE, RMSE, MAPE and WMAPE."""
    rows = []
    for path in sorted(out_dir.glob("*.npz")):
        if path.name.endswith(".tmp.npz"):
            continue
        sums = ErrorSums.load(path)
        name, draw = path.stem.split("__")
        rows.append({"pass": name, "draw": int(draw), **sums.summary()})
    if rows:
        with open(out_dir / "summary.csv", "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--network", required=True, choices=sorted(config.DATASETS))
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--runs", type=Path, nargs="+", required=True, help="run directories scored with best.pt")
    parser.add_argument("--alt-runs", type=Path, nargs="*", default=[],
                        help="run directories whose best_alt.pt is also scored, on the controlled conditions only")
    parser.add_argument("--draws", type=int, default=10, help="number of test protocol seeds, from the first")
    parser.add_argument("--outage-draws", type=int, default=0,
                        help="protocol seeds per persistent-outage level for the best.pt checkpoints (0: none)")
    parser.add_argument("--partition", default="test", choices=("test", "calibration"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if not 1 <= args.draws <= len(config.TEST_PROTOCOL_SEEDS):
        raise SystemExit(f"--draws must lie in 1..{len(config.TEST_PROTOCOL_SEEDS)}")
    ctx = Context(args.network, args.data_dir)
    draws = config.TEST_PROTOCOL_SEEDS[:args.draws]
    main_passes = standard_passes(ctx.conditions, draws)
    main_passes += outage_passes(draws=config.TEST_PROTOCOL_SEEDS[:args.outage_draws])
    entries = [Entry(Path(r), "best.pt", main_passes) for r in args.runs]
    entries += [Entry(Path(r), "best_alt.pt", standard_passes(ctx.conditions, draws)) for r in args.alt_runs]
    score_entries(entries, ctx, args.device, args.batch_size, args.partition,
                  log=lambda m: print(m, flush=True))
    for e in entries:
        summarize(e.out_dir(args.partition))
    print("scoring finished", flush=True)


if __name__ == "__main__":
    main()
