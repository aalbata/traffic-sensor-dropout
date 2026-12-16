"""Runs every test script of the package in turn and reports which passed.

Usage: python tests/run_tests.py [--device cuda|cpu] [--data-dir <folder with the benchmark files>]

Model checks run on the first GPU when one is available and on the CPU
otherwise. Checks that need the benchmark files, a released run or a GPU are
reported as skipped when these are absent, and the summary counts them.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OPTIONS = {"test_pipeline.py": ("--device",), "test_components.py": ("--device", "--data-dir"),
           "test_training_smoke.py": ("--device",), "test_uncertainty.py": ("--data-dir",)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", help="cuda or cpu (default: cuda when a GPU is available)")
    parser.add_argument("--data-dir", type=Path, help="folder with the benchmark files (default: data)")
    args = parser.parse_args()
    values = {"--device": args.device, "--data-dir": args.data_dir}
    environment = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    failed, skipped_total = [], 0
    for script in sorted(HERE.glob("test_*.py")):
        command = [sys.executable, str(script)]
        for option in OPTIONS.get(script.name, ()):
            if values[option] is not None:
                command += [option, str(values[option])]
        started = time.time()
        skipped = 0
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=environment,
                              text=True, encoding="utf-8", errors="replace") as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                skipped += line.startswith("skipped ") or ": skipped (" in line
        code = process.returncode
        note = f" ({skipped} check{'s' if skipped != 1 else ''} skipped)" if skipped else ""
        print(f"{script.name}: {'passed' if code == 0 else f'failed (exit code {code})'} "
              f"in {time.time() - started:.0f} s{note}", flush=True)
        skipped_total += skipped
        if code != 0:
            failed.append(script.name)
    if failed:
        print(f"failed: {', '.join(failed)}")
    elif skipped_total:
        print(f"all test scripts passed; {skipped_total} check{'s' if skipped_total != 1 else ''} skipped "
              "because the benchmark files, a released run or a GPU are absent")
    else:
        print("all test scripts passed, no check skipped")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
