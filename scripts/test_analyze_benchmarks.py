#!/usr/bin/env python3
"""Checks the benchmark analysis script on the synthetic fixture only."""

import csv
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "tests" / "fixtures" / "benchmarks" / "synthetic_raw.csv"
MEMORY = ROOT / "tests" / "fixtures" / "benchmarks" / "synthetic_memory.csv"
SCRIPT = ROOT / "scripts" / "analyze_benchmarks.py"


def main():
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory)
        completed = subprocess.run(
            [sys.executable, str(SCRIPT), "--raw", str(RAW), "--memory", str(MEMORY), "--output-dir", str(output)],
            check=False,
            text=True,
            capture_output=True,
        )
        if completed.returncode != 0:
            sys.stderr.write(completed.stdout + completed.stderr)
            return completed.returncode
        if "synthetic 1" not in completed.stdout:
            sys.stderr.write("analysis did not mark the fixture as synthetic\n")
            return 1
        with (output / "summary.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        match = [
            row
            for row in rows
            if row["tp_size"] == "2" and row["batch_size"] == "1" and row["prompt_length"] == "16"
        ]
        if len(match) != 1:
            sys.stderr.write("missing TP=2 summary row\n")
            return 1
        row = match[0]
        if row["dataset"] != "synthetic" or row["sample_count"] != "2":
            sys.stderr.write("error row was included or the dataset label changed\n")
            return 1
        speedup = float(row["prefill_speedup"])
        efficiency = float(row["prefill_efficiency_percent"])
        if abs(speedup - (100.0 / 60.0)) > 1e-9 or abs(efficiency - (100.0 * speedup / 2.0)) > 1e-9:
            sys.stderr.write(f"unexpected speedup {speedup} efficiency {efficiency}\n")
            return 1
        if not (output / "speedup.svg").is_file():
            sys.stderr.write("missing speedup figure\n")
            return 1
        if "SYNTHETIC" not in (output / "speedup.svg").read_text():
            sys.stderr.write("synthetic figure is not labeled\n")
            return 1
        note = (output / "communication_overhead_skipped.txt").read_text()
        if "not generated" not in note:
            sys.stderr.write("communication figure should stay absent\n")
            return 1
        absent = [row for row in rows if row["tp_size"] == "4"]
        if absent:
            sys.stderr.write("TP=4 was invented\n")
            return 1
    print("analyze_benchmarks synthetic test passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
