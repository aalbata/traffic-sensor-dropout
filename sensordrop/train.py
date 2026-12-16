"""Training of one model and seed with curriculum corruption, selection-based checkpointing and resume.

After each epoch the model is scored on the frozen selection composite, in which
each selection window carries one of the nine controlled conditions, and on the
same windows with clean history. The checkpoint with the lowest composite MAE is
kept as best.pt; the checkpoint with the lowest MAE over composite and clean
windows together is kept as best_alt.pt for the selection-sensitivity analysis.
The run resumes from last.pt when interrupted. A finished run can be continued
to a longer budget (sensordrop.budget): it resumes from its last state, epochs
after its original budget keep the condition probabilities of the original
budget's last epoch, and run.json records the continued budget as
extended_epochs.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch

from . import config, curriculum, data, graphs, masks, outages
from .evaluate import ErrorSums, evaluate
from .features import build_batch
from .losses import training_loss
from .models import build_model, count_parameters


class Context:
    """Data, graphs and mask generator for one network."""

    def __init__(self, network: str, data_dir: Path, road_graph: str = "distances"):
        self.network = network
        self.data_dir = Path(data_dir)
        self._outages = None
        self.prepared = data.prepare(data.load_dataset(network, data_dir))
        series = self.prepared.series
        distance = graphs.haversine_km(series.latitude, series.longitude)
        self.order = graphs.neighbor_order(distance)
        self.near = self.order[:, 1:config.PHYSICAL_NEIGHBORS + 1]
        self.physical = graphs.physical_support(distance, config.PHYSICAL_NEIGHBORS)
        distances_csv = Path(data_dir) / config.DATASETS[network]["distances_file"]
        self.road = graphs.road_adjacency(distances_csv, series.sensor_ids)
        self.generator = masks.RemovalGenerator(series.num_nodes, self.order)
        self.conditions = config.conditions(series.num_nodes)

    def outage_generator(self) -> outages.OutageGenerator:
        """Persistent-outage generator whose gap durations come from the METR-LA training partition."""
        if self._outages is None:
            series = self.prepared.series if self.network == "metr-la" else data.load_dataset("metr-la", self.data_dir)
            pool, share = outages.natural_durations(series, data.partition_bounds(series.steps)["train"][1])
            self._outages = outages.OutageGenerator(pool, share, self.prepared.num_nodes)
        return self._outages

    def selection_groups(self):
        """The nine composite groups followed by the clean group, as (condition, origins, keys)."""
        windows = self.prepared.windows("selection")
        assignment = masks.selection_assignment(len(windows))
        groups = []
        for a in range(9):
            cond = self.conditions[1 + a]
            origins = windows[assignment == a]
            keys = [masks.window_key(masks.DOMAIN_SELECTION, config.SELECTION_PROTOCOL_SEED, cond, int(t))
                    for t in origins]
            groups.append((cond, origins, keys))
        clean = self.conditions[0]
        groups.append((clean, windows, [masks.window_key(masks.DOMAIN_SELECTION, config.SELECTION_PROTOCOL_SEED,
                                                         clean, int(t)) for t in windows]))
        return groups


def run_directory(root: Path, network: str, model_name: str, variant: str, tag: str, seed: int) -> Path:
    name = model_name if variant == "progressive" else f"{model_name}__{variant}"
    if tag:
        name = f"{name}__{tag}"
    return Path(root) / network / name / f"seed{seed}"


def _selection_scores(model, ctx: Context, groups, batch_size: int, device: str) -> tuple[float, float]:
    composite_abs = composite_n = 0.0
    for cond, origins, keys in groups[:9]:
        sums: ErrorSums = evaluate(model, ctx.prepared, origins, cond, ctx.generator, keys, ctx.near, batch_size, device,
                                   groups=False)
        composite_abs += sums.abs_error.sum()
        composite_n += sums.count.sum()
    cond, origins, keys = groups[9]
    clean = evaluate(model, ctx.prepared, origins, cond, ctx.generator, keys, ctx.near, batch_size, device, groups=False)
    primary = composite_abs / composite_n
    alternative = (composite_abs + clean.abs_error.sum()) / (composite_n + clean.count.sum())
    return float(primary), float(alternative)


def _save_atomic(obj, path: Path) -> None:
    """torch.save to a temporary file, then replace path, so an interruption never leaves a partial file."""
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _trim_log(log_path: Path, last_epoch: int) -> None:
    """Drop log rows after last_epoch: an interruption between the log row and last.pt leaves such a row."""
    if not log_path.exists():
        return
    with open(log_path, newline="") as handle:
        rows = list(csv.reader(handle))
    if not rows:
        return
    kept = [rows[0]] + [r for r in rows[1:] if r and r[0].isdigit() and int(r[0]) <= last_epoch]
    if len(kept) == len(rows):
        return
    tmp = log_path.with_name(log_path.name + ".tmp")
    with open(tmp, "w", newline="") as handle:
        csv.writer(handle).writerows(kept)
    os.replace(tmp, log_path)


def _record_extension(info_path: Path, epochs: int) -> None:
    """Record the continued budget in run.json (written to a temporary file, then replaced)."""
    info = json.loads(info_path.read_text())
    if info.get("extended_epochs") == epochs:
        return
    info["extended_epochs"] = epochs
    tmp = info_path.with_name(info_path.name + ".tmp")
    tmp.write_text(json.dumps(info, indent=2))
    os.replace(tmp, info_path)


def train(network: str, model_name: str, seed: int, data_dir: Path, runs_dir: Path, epochs: int = config.EPOCHS,
          variant: str = "progressive", options: dict | None = None, tag: str = "", device: str = "cpu",
          eval_batch: int = 64, ctx: Context | None = None, loss_weights: dict | None = None,
          limit_batches: int = 0) -> Path:
    """Train one model and seed; returns the run directory.

    options are model constructor arguments and loss_weights overrides of
    config.LOSS_WEIGHTS (a weight of zero removes the term); both are recorded in
    run.json. limit_batches > 0 stops each epoch after that many minibatches and
    serves only pipeline checks.
    """
    options = options or {}
    unknown = set(loss_weights or {}) - set(config.LOSS_WEIGHTS)
    if unknown:
        raise ValueError(f"unknown loss terms {sorted(unknown)}; choose from {sorted(config.LOSS_WEIGHTS)}")
    weights = {**config.LOSS_WEIGHTS, **(loss_weights or {})}
    run_dir = run_directory(runs_dir, network, model_name, variant, tag, seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    done_path = run_dir / "done.json"
    if done_path.exists():
        if json.loads(done_path.read_text())["epoch"] >= epochs:
            return run_dir
        # Continuation of a finished run: record the longer budget before the run counts as unfinished again.
        _record_extension(run_dir / "run.json", epochs)
        done_path.unlink()
    ctx = ctx or Context(network, data_dir)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)

    model = build_model(model_name, ctx.prepared.num_nodes, ctx.physical, ctx.road, seed=seed, **options).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
    state = {"epoch": 0, "step": 0, "best": float("inf"), "best_alt": float("inf"), "best_epoch": 0,
             "best_alt_epoch": 0}
    if (run_dir / "last.pt").exists():
        # Loaded on the CPU: the random-number states must stay CPU tensors, and
        # load_state_dict places model and optimizer tensors on the model's device.
        saved = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        state = saved["state"]
        torch.set_rng_state(saved["rng"])
        if device.startswith("cuda") and saved.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(saved["cuda_rng"])
        _trim_log(run_dir / "log.csv", state["epoch"])
        base_epochs = int(json.loads((run_dir / "run.json").read_text())["epochs"])
        if epochs < max(state["epoch"], base_epochs):
            raise ValueError(f"{run_dir}: budget {epochs} is below the run's budget {base_epochs} "
                             f"or its last epoch {state['epoch']}")
        if epochs > base_epochs:
            _record_extension(run_dir / "run.json", epochs)
    else:
        base_epochs = epochs
        (run_dir / "run.json").write_text(json.dumps({
            "network": network, "model": model_name, "seed": seed, "epochs": epochs, "curriculum": variant,
            "options": options, "loss_weights": weights, "limit_batches": limit_batches,
            "parameters": count_parameters(model), "device": device,
            "threads": torch.get_num_threads(), "torch": torch.__version__, "python": platform.python_version(),
            "numpy": np.__version__, "platform": platform.platform(), "processor": platform.processor(),
            "gpu": torch.cuda.get_device_name(0) if device.startswith("cuda") else None,
        }, indent=2))

    train_windows = ctx.prepared.windows("train")
    groups = ctx.selection_groups()
    log_path = run_dir / "log.csv"
    for epoch in range(state["epoch"] + 1, epochs + 1):
        started = time.time()
        probabilities = curriculum.probabilities(variant, min(epoch, base_epochs), base_epochs)
        order = train_windows[masks.epoch_order(seed, epoch, len(train_windows))]
        model.train()
        totals = {"loss": 0.0, "forecast": 0.0, "nll": 0.0, "rec": 0.0, "rel": 0.0}
        batches = 0
        for b, start in enumerate(range(0, len(order), config.BATCH_SIZE)):
            if limit_batches and b >= limit_batches:
                break
            origins = order[start:start + config.BATCH_SIZE]
            cond = ctx.conditions[masks.batch_condition(seed, epoch, b, probabilities)]
            keys = [masks.window_key(masks.DOMAIN_TRAIN, seed, cond, int(t), epoch=epoch) for t in origins]
            removal, _ = ctx.generator.batch(cond, keys)
            batch = build_batch(ctx.prepared, origins, removal).to(device)
            outputs = model(batch.x, batch.future_calendar, target=batch.target, step=state["step"],
                            fallback=batch.fallback)
            loss, terms = training_loss(outputs, batch, weights)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP_NORM)
            optimizer.step()
            state["step"] += 1
            batches += 1
            totals["loss"] += loss.item()
            for k, v in terms.items():
                totals[k] += float(v.detach()) if torch.is_tensor(v) else float(v)
        train_seconds = time.time() - started
        primary, alternative = _selection_scores(model, ctx, groups, eval_batch, device)
        if primary < state["best"]:
            state["best"], state["best_epoch"] = primary, epoch
            _save_atomic(model.state_dict(), run_dir / "best.pt")
        if alternative < state["best_alt"]:
            state["best_alt"], state["best_alt_epoch"] = alternative, epoch
            _save_atomic(model.state_dict(), run_dir / "best_alt.pt")
        state["epoch"] = epoch
        row = {"epoch": epoch, **{k: v / batches for k, v in totals.items()}, "selection_mae": primary,
               "selection_mae_with_clean": alternative, "train_seconds": round(train_seconds, 1),
               "epoch_seconds": round(time.time() - started, 1)}
        new_file = not log_path.exists()
        with open(log_path, "a", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            if new_file:
                writer.writeheader()
            writer.writerow(row)
        checkpoint = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "state": state,
                      "rng": torch.get_rng_state(),
                      "cuda_rng": torch.cuda.get_rng_state() if device.startswith("cuda") else None}
        _save_atomic(checkpoint, run_dir / "last.pt")
    (run_dir / "done.tmp").write_text(json.dumps(state, indent=2))
    os.replace(run_dir / "done.tmp", run_dir / "done.json")
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--network", required=True, choices=sorted(config.DATASETS))
    parser.add_argument("--model", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(config.TRAINING_SEEDS))
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--curriculum", default="progressive", choices=curriculum.VARIANTS)
    parser.add_argument("--options", default="{}", help="JSON dictionary of model options")
    parser.add_argument("--loss-weights", default="{}", help='JSON dictionary of loss-weight overrides, e.g. {"rec": 0}')
    parser.add_argument("--tag", default="")
    parser.add_argument("--limit-batches", type=int, default=0, help="minibatches per epoch, for pipeline checks only")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=0)
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    if args.device.startswith("cuda"):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    ctx = Context(args.network, args.data_dir)
    for seed in args.seeds:
        path = train(args.network, args.model, seed, args.data_dir, args.runs_dir, args.epochs, args.curriculum,
                     json.loads(args.options), args.tag, args.device, ctx=ctx,
                     loss_weights=json.loads(args.loss_weights), limit_batches=args.limit_batches)
        print(f"finished {path}", flush=True)


if __name__ == "__main__":
    main()
