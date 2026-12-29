#!/usr/bin/env python3
"""How much memory does it take to score flows: the C++ engine against XGBoost in Python?

Runs each scorer as its own process on one tick (1,024 flows) and on the whole test split,
and reads the peak memory footprint macOS records for it (``/usr/bin/time -l``). The
footprint is memory the process itself takes up; code shared with other processes does not
count. "Python, libraries loaded" scores nothing: it is what importing numpy and XGBoost costs.

    PYTHONPATH=src $PY scripts/bench_memory.py data/processed/cicids2017_improved \\
        models/cicids2017_e1_xgboost models/cicids2017_e1_logreg.slm
"""

from __future__ import annotations

import argparse
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

from sentinelml.models.dataset import load_manifest

IMPORTS = "import sys, numpy as np, xgboost as xgb\n"
# Infinities become NaN a slice at a time, so that preparing the input adds no large copy.
XGBOOST = (
    IMPORTS
    + """
model, features, k, threads = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
X = np.fromfile(features, dtype="<f4").reshape(-1, k)
for start in range(0, len(X), 4096):
    part = X[start : start + 4096]
    part[np.isinf(part)] = np.nan
booster = xgb.Booster({"nthread": threads}, model_file=model)
booster.inplace_predict(X, predict_type="margin")
"""
)


def peak_footprint(command: list[str]) -> int:
    """Bytes of the largest footprint the process reached."""
    done = subprocess.run(["/usr/bin/time", "-l", *command], capture_output=True, text=True)
    found = re.search(r"(\d+)\s+peak memory footprint", done.stderr)
    if done.returncode != 0 or not found:
        raise RuntimeError(f"{command[0]} failed:\n{done.stderr}")
    return int(found[1])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("trees", type=Path, help="XGBoost model without its .stm / .ubj ending")
    parser.add_argument("linear", type=Path)
    parser.add_argument("--tool", type=Path, default=Path("build/release/cpp/sentinel_score"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--tick", type=int, default=1024)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args(argv)

    k = int(load_manifest(args.out_dir)["n_features"])
    everything = args.out_dir / "test.f32"
    stm, ubj = (str(args.trees.with_suffix(ending)) for ending in (".stm", ".ubj"))
    threads = str(args.threads)
    with tempfile.TemporaryDirectory() as scratch:
        tick = Path(scratch) / "tick.f32"
        with everything.open("rb") as source:
            tick.write_bytes(source.read(args.tick * k * 4))
        print(f"peak footprint in MB, {threads} threads, median [min-max] of {args.repeats}")
        for flows in (tick, everything):
            size = flows.stat().st_size
            print(f"\n{size // (4 * k):,} flows, {size / 1e6:.1f} MB of features")
            for name, command in (
                ("C++ engine, linear", [str(args.tool), str(args.linear), str(flows), threads]),
                ("C++ engine, XGBoost", [str(args.tool), stm, str(flows), threads]),
                (
                    "Python, XGBoost",
                    [sys.executable, "-c", XGBOOST, ubj, str(flows), str(k), threads],
                ),
                ("Python, libraries loaded", [sys.executable, "-c", IMPORTS]),
            ):
                peaks = [peak_footprint(command) / 1e6 for _ in range(args.repeats)]
                middle = statistics.median(peaks)
                print(f"  {name:26}{middle:8.1f}  [{min(peaks):.1f}-{max(peaks):.1f}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
