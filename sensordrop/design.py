"""Gaps of the METR-LA training partition, written to design.json for the table of failure conditions.

Persistent outages (sensordrop.outages) draw out-of-service durations from the
individual sensor gaps in the training partition of METR-LA, the network whose
history contains natural gaps, and the Persistent-nat level uses the share of
sensor time that these gaps cover. This module reads the benchmark file, builds
the duration pool exactly as the scoring does (sensordrop.outages.
natural_durations) and writes to <out>/design.json the share, the number of
gaps and the distribution of their lengths in five-minute steps.
sensordrop.tables reads the share for the table of failure conditions.

Usage: python -m sensordrop.design --data-dir <folder with the benchmark files> --out <results folder>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import config, data, outages

NETWORK = "metr-la"


def gap_statistics(data_dir: Path) -> dict:
    """Share of sensor time in the natural gaps of the METR-LA training partition and their length distribution."""
    series = data.load_dataset(NETWORK, data_dir)
    train_end = data.partition_bounds(series.steps)["train"][1]
    pool, share = outages.natural_durations(series, train_end)
    missing = ~series.native[:train_end]
    return {"network": NETWORK, "sensors": int(series.num_nodes), "training_steps": int(train_end),
            "steps_without_any_reading": int(missing.all(axis=1).sum()),
            "minimum_gap_steps": int(outages.MIN_GAP_STEPS), "step_minutes": config.STEP_MINUTES,
            "natural_share": share, "gaps": int(pool.size), "median_steps": float(np.median(pool)),
            "mean_steps": float(pool.mean()), "p90_steps": float(np.percentile(pool, 90)),
            "max_steps": int(pool.max())}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True, help="folder with the benchmark files")
    parser.add_argument("--out", type=Path, required=True, help="results folder")
    args = parser.parse_args(argv)
    values = gap_statistics(args.data_dir)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "design.json").write_text(json.dumps(values, indent=1))
    print(f"natural out-of-service share {100 * values['natural_share']:.2f}% from {values['gaps']} gaps; "
          f"written to {args.out / 'design.json'}")


if __name__ == "__main__":
    main()
