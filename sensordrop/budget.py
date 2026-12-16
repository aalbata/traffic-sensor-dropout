"""The training-budget criterion and the continuation of runs that are still improving.

A run's selection MAE is still falling when the lowest selection-composite MAE of
its last five epochs is more than 0.5% below the lowest of the earlier epochs. A
run that finishes its budget (30 epochs) while still falling is continued from
its last state to one and a half times that budget (45 epochs); the criterion is
then evaluated again and recorded, without a further continuation.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

TOLERANCE = 0.005
LAST_EPOCHS = 5


def falling(mae: list[float], tolerance: float = TOLERANCE, last: int = LAST_EPOCHS) -> tuple[bool, float, float]:
    """Whether a sequence of per-epoch selection MAE values is still falling at its last epoch.

    True if the lowest value of the last `last` epochs is more than `tolerance`
    (relative) below the lowest of the earlier epochs. Returns the decision and
    the two minima.
    """
    if len(mae) <= last:
        raise ValueError(f"{len(mae)} epochs, too few for the check")
    earlier, final = min(mae[:-last]), min(mae[-last:])
    return final < (1.0 - tolerance) * earlier, earlier, final


def still_falling(log_csv: Path, tolerance: float = TOLERANCE, last: int = LAST_EPOCHS) -> tuple[bool, float, float]:
    """The criterion on the selection-composite MAE column of a training log."""
    with open(log_csv, newline="") as handle:
        mae = [float(r["selection_mae"]) for r in csv.DictReader(handle)]
    try:
        return falling(mae, tolerance, last)
    except ValueError as error:
        raise ValueError(f"{log_csv}: {error}") from None


def check_window(epochs: int) -> int:
    """Epochs in the final window of the criterion: five, or one for budgets of five epochs or fewer."""
    return LAST_EPOCHS if epochs > LAST_EPOCHS else 1


def extended_epochs(epochs: int) -> int:
    """The continued budget of a run with an `epochs`-epoch budget: one and a half times, rounded half up."""
    return (3 * epochs + 1) // 2


def finished_epoch(run_dir: Path) -> int:
    """The last epoch of a finished run, 0 if the run has not finished."""
    done = Path(run_dir) / "done.json"
    return int(json.loads(done.read_text())["epoch"]) if done.exists() else 0


def target_epochs(run_dir: Path, epochs: int) -> int:
    """The epoch a run must reach: its budget, or the continued budget once it has been or must be continued."""
    run_dir = Path(run_dir)
    info = run_dir / "run.json"
    if info.exists():
        continued = json.loads(info.read_text()).get("extended_epochs")
        if continued:
            return int(continued)
    if finished_epoch(run_dir) >= epochs and still_falling(run_dir / "log.csv", last=check_window(epochs))[0]:
        return extended_epochs(epochs)
    return epochs
