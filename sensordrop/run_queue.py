"""Run the jobs of sensordrop.plan one at a time on one GPU, with logging, resumption and checks.

Before each job the queue waits until no other process computes on the GPU
(it never stops a foreign process). Each job runs in its own process; finished
jobs are skipped, an interrupted training run resumes from its last epoch, and
scoring resumes from its saved passes. After each training run the
training-budget criterion of sensordrop.budget is applied to its selection log
and recorded; a run still improving at the end of its 30-epoch budget is
continued at once to 45 epochs. The GPU state is logged every 15 seconds, and
the system is kept awake while the queue runs (Windows).

Files in RUNS_DIR/queue: queue_log.csv (one row per job run), gpu_log.csv,
budget_checks.csv, jobs/<number>.log (output of each job; a later run under a number
whose log exists, such as a continuation or a job added to the plan, writes
jobs/<number>_2.log, _3 and so on) and queue.pid. To stop
after the current job, create RUNS_DIR/queue/STOP; to stop at once, end the
process tree, for example taskkill /PID <pid in queue.pid> /T /F; the queue
refuses to start while the process in queue.pid is still running. While the
computer runs on battery the next job is held until mains power returns.
"""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from . import config, plan
from .budget import check_window, extended_epochs, finished_epoch
from .budget import still_falling as budget_check  # noqa: F401  (name used by the tests)

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
GPU_FIELDS = ("temperature.gpu", "utilization.gpu", "memory.used", "power.draw", "clocks.sm", "pstate",
              "clocks_event_reasons.active")


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def gpu_processes() -> list[str]:
    """Processes computing on the GPU, as reported by nvidia-smi."""
    result = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
                            capture_output=True, text=True, timeout=60)
    if result.returncode != 0:
        raise RuntimeError(f"nvidia-smi failed: {result.stderr.strip()}")
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def gpu_state() -> list[str]:
    result = subprocess.run(["nvidia-smi", f"--query-gpu={','.join(GPU_FIELDS)}", "--format=csv,noheader,nounits"],
                            capture_output=True, text=True, timeout=60)
    return [v.strip() for v in result.stdout.strip().split(",")] if result.returncode == 0 else ["error"]


def keep_awake(active: bool) -> None:
    """Ask Windows not to sleep while the queue runs; no effect elsewhere."""
    if sys.platform == "win32":
        import ctypes
        es_continuous, es_system_required = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(es_continuous | (es_system_required if active else 0))


def append_row(path: Path, header: list[str], row: list) -> None:
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if new:
            writer.writerow(header)
        writer.writerow(row)


class GpuLogger(threading.Thread):
    """Appends the GPU state and the number of compute processes to a CSV file every interval seconds."""

    def __init__(self, path: Path, interval: float = 15.0):
        super().__init__(daemon=True)
        self.path, self.interval = path, interval
        self.stopped = threading.Event()

    def run(self) -> None:
        while not self.stopped.is_set():
            try:
                append_row(self.path, ["utc", *GPU_FIELDS, "compute_processes"],
                           [utc_now(), *gpu_state(), len(gpu_processes())])
            except Exception as error:  # noqa: BLE001 - the log must not stop the queue
                append_row(self.path, ["utc", *GPU_FIELDS, "compute_processes"], [utc_now(), f"error: {error}"])
            self.stopped.wait(self.interval)


def wait_for_free_gpu(log, poll: float = 30.0) -> str:
    """Block until no process computes on the GPU; returns a note for the job log."""
    waited = 0.0
    while True:
        busy = gpu_processes()
        if not busy:
            return f"GPU free at {utc_now()}" + (f" after waiting {waited:.0f} s" if waited else "")
        if waited == 0.0 or waited % 600 < poll:
            log(f"waiting: other processes on the GPU: {'; '.join(busy)}")
        time.sleep(poll)
        waited += poll


def job_log(queue_dir: Path, number: int) -> Path:
    """jobs/<number>.log, or the first jobs/<number>_<k>.log (k = 2, 3, ...) not yet written."""
    path = queue_dir / "jobs" / f"{number:03d}.log"
    k = 2
    while path.exists():
        path = queue_dir / "jobs" / f"{number:03d}_{k}.log"
        k += 1
    return path


def run_job(command: list[str], log_path: Path) -> int:
    env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8", PYTHONIOENCODING="utf-8")
    with open(log_path, "a", encoding="utf-8") as handle:
        handle.write(f"# {utc_now()} UTC: {' '.join(command)}\n")
        handle.flush()
        process = subprocess.Popen(command, cwd=PACKAGE_ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
        try:
            return process.wait()
        except KeyboardInterrupt:
            if sys.platform == "win32":
                subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True)
            else:
                process.terminate()
            raise


def on_mains_power() -> bool:
    """True unless Windows reports that the computer runs on battery."""
    if os.name != "nt":
        return True
    import ctypes

    class PowerStatus(ctypes.Structure):
        _fields_ = [("ACLineStatus", ctypes.c_ubyte), ("BatteryFlag", ctypes.c_ubyte),
                    ("BatteryLifePercent", ctypes.c_ubyte), ("SystemStatusFlag", ctypes.c_ubyte),
                    ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]

    status = PowerStatus()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
        return True
    return status.ACLineStatus != 0


def wait_for_mains_power(log, poll: float = 60.0) -> None:
    """Hold the next job while the computer runs on battery."""
    if on_mains_power():
        return
    log("waiting: the computer runs on battery; the next job starts when mains power returns")
    while not on_mains_power():
        time.sleep(poll)
    log("mains power is back")


def gpu_temperature() -> int | None:
    """GPU temperature in degrees C from nvidia-smi, or None if it cannot be read."""
    result = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                            capture_output=True, text=True)
    try:
        return int(result.stdout.strip().splitlines()[0])
    except (ValueError, IndexError):
        return None


def wait_for_cool_gpu(below: int = 50, limit: float = 900.0, poll: float = 15.0) -> str:
    """Wait until the GPU is below `below` C, at most `limit` seconds, so that timings start from a cool GPU."""
    waited = 0.0
    while True:
        temperature = gpu_temperature()
        if temperature is None or temperature < below or waited >= limit:
            return f"GPU at {temperature} C after {waited:.0f} s of cooling"
        time.sleep(poll)
        waited += poll


def running_queue(queue_dir: Path) -> int | None:
    """Process id recorded in queue_dir/queue.pid if that process is a running Python process."""
    pid_file = queue_dir / "queue.pid"
    try:
        pid = int(pid_file.read_text().strip())
    except (OSError, ValueError):
        return None
    if pid == os.getpid():
        return None
    result = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH", "/FO", "CSV"], capture_output=True, text=True)
    return pid if "python" in result.stdout.lower() else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--blocks", nargs="+", default=list(plan.BLOCK_ORDER), choices=list(plan.BLOCK_ORDER))
    parser.add_argument("--train-first", action="store_true",
                        help="train every model of the chosen blocks before any scoring (default: score each block "
                             "right after its training)")
    parser.add_argument("--dry-run", action="store_true", help="list the jobs and their state, run nothing")
    parser.add_argument("--check", action="store_true",
                        help="pipeline check: one seed, 2 epochs of 20 minibatches, calibration windows only")
    args = parser.parse_args()
    runs_dir = args.runs_dir.resolve()
    data_dir = args.data_dir.resolve()
    queue_dir = runs_dir / "queue"
    if args.check:
        args.epochs = 2
    jobs = plan.jobs(tuple(args.blocks), train_first=args.train_first, check=args.check, epochs=args.epochs)

    def log(message: str) -> None:
        line = f"{utc_now()} {message}"
        print(line, flush=True)
        with open(queue_dir / "queue.txt", "a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    if args.dry_run:
        for number, job in enumerate(jobs, 1):
            state = "done" if job.done(runs_dir) else "pending"
            print(f"{number:3d} {state:7s} {job.block} {job.name}")
        return

    (queue_dir / "jobs").mkdir(parents=True, exist_ok=True)
    other = running_queue(queue_dir)
    if other is not None:
        sys.exit(f"a queue is already running in {queue_dir} (process {other}); stop it before starting another")
    (queue_dir / "queue.pid").write_text(str(os.getpid()))
    (queue_dir / "STOP").unlink(missing_ok=True)
    keep_awake(True)
    logger = GpuLogger(queue_dir / "gpu_log.csv")
    logger.start()
    log(f"queue started: {len(jobs)} jobs, device {args.device}, {args.threads} threads, epochs {args.epochs}")
    try:
        for number, job in enumerate(jobs, 1):
            # A training job runs a second time when its run must be continued to 45 epochs.
            while not job.done(runs_dir):
                if (queue_dir / "STOP").exists():
                    log("STOP file found; queue stopped before the next job")
                    return
                wait_for_mains_power(log)
                note = wait_for_free_gpu(log)
                if isinstance(job, plan.EfficiencyJob):
                    note += "; " + wait_for_cool_gpu()
                epochs, name = args.epochs, job.name
                if isinstance(job, plan.TrainJob):
                    epochs = job.target_epochs(runs_dir)
                    if epochs != job.epochs:
                        name = f"{job.name}, continued to epoch {epochs}"
                started = time.time()
                start_utc = utc_now()
                log_path = job_log(queue_dir, number)
                log(f"job {number} started: {name} ({note}); output in jobs/{log_path.name}")
                code = run_job(job.command(data_dir, runs_dir, args.device, args.threads, epochs), log_path)
                seconds = time.time() - started
                append_row(queue_dir / "queue_log.csv",
                           ["job", "block", "name", "start_utc", "end_utc", "seconds", "exit_code"],
                           [number, job.block, name, start_utc, utc_now(), round(seconds, 1), code])
                log(f"job {number} ended with code {code} after {seconds / 3600:.2f} h")
                if code != 0:
                    log(f"queue stopped: job {number} failed; see jobs/{log_path.name}")
                    sys.exit(1)
                if not isinstance(job, plan.TrainJob):
                    if not job.done(runs_dir):
                        log(f"queue stopped: job {number} ended without all of its output")
                        sys.exit(1)
                    continue
                run_dir = job.run_dir(runs_dir)
                if finished_epoch(run_dir) < epochs:
                    log(f"queue stopped: job {number} ended before epoch {epochs}")
                    sys.exit(1)
                falling, earlier, final = budget_check(run_dir / "log.csv", last=check_window(epochs))
                append_row(queue_dir / "budget_checks.csv",
                           ["utc", "run", "epochs", "lowest_before_last_epochs", "lowest_last_epochs", "still_falling"],
                           [utc_now(), run_dir.relative_to(runs_dir).as_posix(), epochs, earlier, final, falling])
                if falling and epochs == job.epochs:
                    log(f"job {number}: selection MAE still falling at epoch {epochs} ({final:.4f} against "
                        f"{earlier:.4f}); continuing to epoch {extended_epochs(epochs)}")
        log("queue finished")
    finally:
        logger.stopped.set()
        keep_awake(False)


if __name__ == "__main__":
    main()
