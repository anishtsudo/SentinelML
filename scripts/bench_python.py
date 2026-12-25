#!/usr/bin/env python3
"""Benchmark the pure-Python reference scorer, for the C++-vs-Python comparison.

Times :class:`sentinelml.models.export.SerializedLinearModel` (the stdlib
reference the C++ engine is tested against) over a subset of the materialised
test split, with warmup + repeated iterations and a median, mirroring the C++
``sentinel_bench`` methodology so the rows/s are comparable.

Pure-Python scoring is slow, so this runs on a subset by default; rows/s (a
rate) is the comparable quantity against the C++ engine's full-set number.

    PYTHONPATH=src python scripts/bench_python.py \\
        data/processed/cicids2017_improved models/cicids2017_e1_logreg.slm --rows 20000
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

from sentinelml.experiments.e1 import _subsample
from sentinelml.models.dataset import Dataset, load_split
from sentinelml.models.export import load_linear_model


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", type=Path, help="materialised split directory")
    parser.add_argument("model_path", type=Path, help=".slm model to score with")
    parser.add_argument("--split", default="test")
    parser.add_argument("--rows", type=int, default=20000, help="rows to score (subset)")
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
    args = parser.parse_args(argv)

    full = load_split(args.out_dir, args.split)
    data: Dataset = _subsample(full, args.rows)
    model = load_linear_model(args.model_path)
    if data.n_features != model.n_features:
        raise SystemExit(
            f"feature mismatch: data has {data.n_features}, model expects {model.n_features}"
        )

    for _ in range(args.warmup):
        model.predict_proba(data.X)
    durations: list[float] = []
    for _ in range(args.iters):
        t0 = time.perf_counter()
        model.predict_proba(data.X)
        durations.append(time.perf_counter() - t0)

    median = statistics.median(durations)
    rate = data.n_rows / median if median > 0 else 0.0
    print(f"python reference scorer: {data.n_rows} rows x {model.n_features} features")
    print(f"  iters {args.iters} (warmup {args.warmup})")
    print(f"  median: {median * 1e3:.3f} ms   throughput: {rate / 1e6:.4f} Mrows/s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
