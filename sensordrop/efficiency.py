"""Computational cost of each model on one network and on random subsets of its sensors.

For every model and sensor count the script reports trainable parameters, the
time of one training step (mask generation, input assembly, transfer to the
device, forward, loss, backward and update for a batch of 32 windows), the time
of one inference pass over a batch of 32 windows and over a single window,
the peak GPU memory in training and in inference, and the training time per
epoch derived from the step and inference times (training batches of the
network plus the per-epoch scoring of the selection composite and its clean
copy). Models carry random weights, since the cost does not depend on them.
Subsets are drawn uniformly without replacement from the network's sensors
with a fixed key; a subset keeps its sensors' speeds and road-graph entries,
and its physical graph and cluster sizes are rebuilt for the subset.
GPU work is synchronized before each time stamp, and the GPU clock, power state
and slowdown reasons are recorded after each measurement so that measurements
taken during a thermal slowdown can be recognised.

The measurements are repeated in rounds; each round measures every model at
every sensor count, and the order of the models is rotated from round to round
so that no model is always measured first. Before each timing the timed
operation runs for a warm-up period, so that the GPU has left its idle clock
state. Each timing is the median over its repetitions, and the reported value
of a model and sensor count is the median over the rounds, with the smallest
and largest round value; the records of every round are kept in the output.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from . import config, data, features, graphs, masks
from .losses import training_loss
from .models import build_model, count_parameters

MODELS = ("far-gf-rc", "ms-gru", "graph-wavenet", "dcrnn", "fill-gwn")
SUBSET_SIZES = (50, 100, 200, 325)
DOMAIN_SUBSET = 9
INFERENCE_BATCH = 32
TIMED = ("train_step_s", "inference_batch32_s", "inference_batch64_s", "single_window_ms", "epoch_minutes")
# Slowdown reasons of nvidia-smi: software power cap, hardware slowdown, software and hardware thermal
# slowdown, hardware power brake.
SLOWDOWN_BITS = 0x4 | 0x8 | 0x20 | 0x40 | 0x80


def cpu_name() -> str:
    if sys.platform == "win32":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    return platform.processor()


def environment(device: str) -> dict:
    info = {"device": device, "cpu": cpu_name(), "threads": torch.get_num_threads(), "torch": torch.__version__,
            "numpy": np.__version__, "python": platform.python_version(), "platform": platform.platform(),
            "float32_matmul_precision": torch.get_float32_matmul_precision()}
    if device.startswith("cuda"):
        props = torch.cuda.get_device_properties(device)
        info.update({"gpu": props.name, "gpu_memory_mib": props.total_memory // 2**20, "cuda_runtime": torch.version.cuda,
                     "cudnn": torch.backends.cudnn.version(), "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32})
        try:
            driver = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                    capture_output=True, text=True, timeout=60).stdout.strip()
            info["driver"] = driver
        except OSError:
            pass
    return info


def gpu_state() -> dict:
    fields = ("temperature.gpu", "clocks.sm", "power.draw", "pstate", "clocks_event_reasons.active")
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=60).stdout.strip().split(",")
        return dict(zip(fields, (v.strip() for v in out)))
    except OSError:
        return {}


def subset_series(series: data.SpeedSeries, size: int) -> tuple[data.SpeedSeries, np.ndarray]:
    """A series restricted to `size` sensors drawn without replacement with a fixed key, in their original order."""
    if size >= series.num_nodes:
        return series, np.arange(series.num_nodes)
    chosen = np.sort(np.argsort(masks.uniforms((DOMAIN_SUBSET, size), series.num_nodes), kind="stable")[:size])
    sub = data.SpeedSeries(series.name, series.speed[:, chosen], series.timestamps,
                           [series.sensor_ids[i] for i in chosen], series.latitude[chosen], series.longitude[chosen])
    return sub, chosen


def median_time(fn, repeats: int, synchronize, warmup: float = 0.0) -> tuple[float, int]:
    """Median duration of `repeats` calls of fn, after calling it for at least `warmup` seconds (at least once)."""
    end = time.perf_counter() + warmup
    while True:
        fn()
        synchronize()
        if time.perf_counter() >= end:
            break
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        synchronize()
        times.append(time.perf_counter() - start)
    return float(np.median(times)), len(times)


def measure(name: str, series: data.SpeedSeries, road: np.ndarray, device: str, steps: int, repeats: int,
            warmup: float = 0.0) -> dict:
    cuda = device.startswith("cuda")
    synchronize = (lambda: torch.cuda.synchronize(device)) if cuda else (lambda: None)
    prepared = data.prepare(series)
    nodes = series.num_nodes
    dist = graphs.haversine_km(series.latitude, series.longitude)
    order = graphs.neighbor_order(dist)
    physical = graphs.physical_support(dist, config.PHYSICAL_NEIGHBORS)
    generator = masks.RemovalGenerator(nodes, order)
    conds = config.conditions(nodes)
    train_windows = prepared.windows("train")
    selection = prepared.windows("selection")
    probabilities = config.curriculum_probabilities(config.EPOCHS)

    def train_batch(i: int):
        origins = train_windows[(i * config.BATCH_SIZE) % (len(train_windows) - config.BATCH_SIZE):][:config.BATCH_SIZE]
        cond = conds[masks.batch_condition(17, config.EPOCHS, i, probabilities)]
        keys = [masks.window_key(masks.DOMAIN_TRAIN, 17, cond, int(t), epoch=config.EPOCHS) for t in origins]
        removal, _ = generator.batch(cond, keys)
        return features.build_batch(prepared, origins, removal)

    def selection_batch(size: int):
        origins = selection[:size]
        cond = conds[5]
        keys = [masks.window_key(masks.DOMAIN_SELECTION, config.SELECTION_PROTOCOL_SEED, cond, int(t)) for t in origins]
        removal, _ = generator.batch(cond, keys)
        return features.build_batch(prepared, origins, removal)

    torch.manual_seed(0)
    model = build_model(name, nodes, physical, road, seed=17).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
    counter = {"i": 0}

    def step():
        counter["i"] += 1
        batch = train_batch(counter["i"]).to(device)
        model.train()
        out = model(batch.x, batch.future_calendar, target=batch.target, step=counter["i"], fallback=batch.fallback)
        loss, _ = training_loss(out, batch)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP_NORM)
        optimizer.step()

    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    step()
    synchronize()
    train_s, train_n = median_time(step, steps, synchronize, warmup)
    train_peak = torch.cuda.max_memory_allocated(device) / 2**20 if cuda else None
    state_after_training = gpu_state() if cuda else {}

    model.eval()

    def infer(batch):
        with torch.inference_mode():
            model(batch.x, batch.future_calendar, fallback=batch.fallback)

    batch32 = selection_batch(INFERENCE_BATCH).to(device)
    batch64 = selection_batch(64).to(device)
    single = selection_batch(1).to(device)
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    infer32_s, _ = median_time(lambda: infer(batch32), repeats, synchronize, warmup)
    infer_peak = torch.cuda.max_memory_allocated(device) / 2**20 if cuda else None
    infer64_s, _ = median_time(lambda: infer(batch64), repeats, synchronize, warmup)
    single_s, _ = median_time(lambda: infer(single), repeats, synchronize, warmup)
    state_after_inference = gpu_state() if cuda else {}

    batches = int(np.ceil(len(train_windows) / config.BATCH_SIZE))
    selection_batches = 2 * int(np.ceil(len(selection) / 64))
    epoch_s = train_s * batches + infer64_s * selection_batches
    result = {
        "model": name, "sensors": nodes, "parameters": count_parameters(model),
        "train_step_s": train_s, "train_steps_measured": train_n, "training_batches_per_epoch": batches,
        "inference_repeats": repeats, "warmup_s": warmup,
        "inference_batch32_s": infer32_s, "inference_batch64_s": infer64_s, "single_window_ms": 1000 * single_s,
        "epoch_minutes": epoch_s / 60, "peak_gpu_memory_training_mib": train_peak,
        "peak_gpu_memory_inference_batch32_mib": infer_peak,
        "gpu_after_training": state_after_training, "gpu_after_inference": state_after_inference,
    }
    del model, optimizer
    if cuda:
        torch.cuda.empty_cache()
    return result


def slowed(state: dict) -> bool:
    """True if nvidia-smi reported a power-cap or thermal slowdown reason in this GPU state."""
    try:
        return bool(int(str(state.get("clocks_event_reasons.active", "0")), 16) & SLOWDOWN_BITS)
    except ValueError:
        return False


def summarize(records: list[dict]) -> list[dict]:
    """One record per model and sensor count: medians over the rounds of the timed quantities, with their range."""
    groups: dict = {}
    for r in records:
        groups.setdefault((r["sensors"], r["model"]), []).append(r)
    summary = []
    for rows in groups.values():
        record = {k: v for k, v in rows[0].items()
                  if k not in TIMED and k not in ("round", "measured_utc") and not isinstance(v, (dict, list))}
        for k in TIMED:
            values = [float(r[k]) for r in rows]
            record[k] = float(np.median(values))
            record[f"{k}_min"] = min(values)
            record[f"{k}_max"] = max(values)
        for k in ("peak_gpu_memory_training_mib", "peak_gpu_memory_inference_batch32_mib"):
            values = [r[k] for r in rows if r[k] is not None]
            record[k] = max(values) if values else None
        record["rounds"] = len(rows)
        record["rounds_with_slowdown"] = sum(1 for r in rows if slowed(r.get("gpu_after_training") or {})
                                             or slowed(r.get("gpu_after_inference") or {}))
        record["measured_utc"] = min(r["measured_utc"] for r in rows)
        record["measured_utc_last"] = max(r["measured_utc"] for r in rows)
        summary.append(record)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--network", default="pems-bay", choices=sorted(config.DATASETS))
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    parser.add_argument("--sizes", type=int, nargs="+", default=list(SUBSET_SIZES))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--steps", type=int, default=30, help="training steps measured per model and size")
    parser.add_argument("--repeats", type=int, default=50, help="inference repetitions per model, size and batch")
    parser.add_argument("--pause", type=float, default=20.0, help="seconds of idle time before each measurement")
    parser.add_argument("--rounds", type=int, default=3, help="rounds over all models and sensor counts")
    parser.add_argument("--warmup", type=float, default=1.0, help="seconds of the timed operation before each timing")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("a GPU was requested, but this PyTorch build reports no usable CUDA device")
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True, warn_only=True)
    full = data.load_dataset(args.network, args.data_dir)
    road_full = graphs.road_adjacency(Path(args.data_dir) / config.DATASETS[args.network]["distances_file"],
                                      full.sensor_ids)
    results = {"network": args.network, "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "batch_size": config.BATCH_SIZE, "inference_batch": INFERENCE_BATCH, "rounds": args.rounds,
               "repeats": args.repeats, "steps": args.steps, "warmup_s": args.warmup, "pause_s": args.pause,
               **environment(args.device)}
    records = []
    for round_number in range(1, args.rounds + 1):
        shift = (round_number - 1) % len(args.models)
        order = list(args.models[shift:]) + list(args.models[:shift])
        for size in sorted(set(args.sizes)):
            series, chosen = subset_series(full, size)
            road = road_full[np.ix_(chosen, chosen)]
            for name in order:
                time.sleep(args.pause)
                record = measure(name, series, road, args.device, args.steps, args.repeats, args.warmup)
                record["round"] = round_number
                record["measured_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
                records.append(record)
                print(json.dumps({k: record[k] for k in ("round", "model", "sensors", "train_step_s",
                                                         "inference_batch32_s", "single_window_ms",
                                                         "peak_gpu_memory_training_mib")}), flush=True)
    results["measurements"] = summarize(records)
    results["round_records"] = records
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(results, indent=2))
    tmp.replace(args.out)


if __name__ == "__main__":
    main()
