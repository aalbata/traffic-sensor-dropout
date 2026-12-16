"""Interruption safety of training files and the single-queue guard (no model is trained)."""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sensordrop.run_queue import gpu_temperature, on_mains_power, running_queue  # noqa: E402
from sensordrop.train import _save_atomic, _trim_log  # noqa: E402


def test_trim_log_drops_rows_after_the_saved_epoch_and_partial_rows():
    with tempfile.TemporaryDirectory() as folder:
        log = Path(folder) / "log.csv"
        log.write_text("epoch,loss\r\n1,0.5\r\n2,0.4\r\n3,0.3\r\n4,0.2", newline="")
        _trim_log(log, 3)
        assert log.read_text().splitlines() == ["epoch,loss", "1,0.5", "2,0.4", "3,0.3"]
        log.write_text("epoch,loss\r\n1,0.5\r\n2,0.", newline="")
        _trim_log(log, 1)
        assert log.read_text().splitlines() == ["epoch,loss", "1,0.5"]
        before = log.read_text()
        _trim_log(log, 5)
        assert log.read_text() == before
        _trim_log(Path(folder) / "missing.csv", 2)


def test_save_atomic_leaves_no_temporary_file():
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "best.pt"
        _save_atomic({"w": torch.ones(3)}, path)
        _save_atomic({"w": torch.zeros(3)}, path)
        assert torch.equal(torch.load(path)["w"], torch.zeros(3))
        assert sorted(p.name for p in Path(folder).iterdir()) == ["best.pt"]


def test_running_queue_detects_a_live_process_only():
    with tempfile.TemporaryDirectory() as folder:
        queue_dir = Path(folder)
        assert running_queue(queue_dir) is None
        sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        try:
            (queue_dir / "queue.pid").write_text(str(sleeper.pid))
            assert running_queue(queue_dir) == sleeper.pid
        finally:
            sleeper.kill()
            sleeper.wait()
        assert running_queue(queue_dir) is None
        (queue_dir / "queue.pid").write_text("not a number")
        assert running_queue(queue_dir) is None



def test_power_and_temperature_readings():
    assert isinstance(on_mains_power(), bool)
    temperature = gpu_temperature()
    assert temperature is None or 0 < temperature < 120


if __name__ == "__main__":
    for fn_name, fn in list(globals().items()):
        if fn_name.startswith("test_") and callable(fn):
            fn()
            print(f"passed {fn_name}")
