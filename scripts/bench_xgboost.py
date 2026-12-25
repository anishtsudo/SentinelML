#!/usr/bin/env python3
"""Benchmark XGBoost's own predictor, the fair baseline for the C++ tree engine.

XGBoost's predictor is itself optimised, multi-threaded C++, so unlike the
pure-Python reference (also timed here, on a small subset) it is a real bar to
clear. Uses ``inplace_predict`` on an in-memory float32 matrix, which skips the
DMatrix build. Infinities are mapped to NaN beforehand, untimed (XGBoost rejects
them); the C++ engine does that check inside its timed loop.

    PYTHONPATH=src python scripts/bench_xgboost.py \\
        data/processed/cicids2017_improved models/cicids2017_e1_xgboost.ubj
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import xgboost as xgb

from sentinelml.models.dataset import load_manifest
from sentinelml.models.tree_export import load_tree_model
from sentinelml.models.zoo import _as_matrix


def median_seconds(fn: Callable[[], object], iters: int, warmup: int) -> float:
    for _ in range(warmup):
        fn()
    durations = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        durations.append(time.perf_counter() - t0)
    return statistics.median(durations)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("native_model", type=Path, help="XGBoost .ubj (its .stm sits beside it)")
    parser.add_argument("--split", default="test")
    parser.add_argument("--threads", default="1,2,4,8")
    parser.add_argument("--iters", type=int, default=15)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--tick", type=int, default=1024, help="rows in the small-batch timing")
    parser.add_argument("--python-rows", type=int, default=2000)
    args = parser.parse_args(argv)

    k = int(load_manifest(args.out_dir)["n_features"])
    raw = np.fromfile(args.out_dir / f"{args.split}.f32", dtype="<f4").reshape(-1, k)
    X = np.ascontiguousarray(_as_matrix(raw))
    booster = xgb.Booster(model_file=args.native_model)

    print(f"XGBoost {xgb.__version__} inplace_predict, {len(X)} rows, {args.iters} iters")
    for threads in (int(t) for t in args.threads.split(",")):
        booster.set_param({"nthread": threads})
        full = median_seconds(lambda: booster.inplace_predict(X), args.iters, args.warmup)
        tick = median_seconds(lambda: booster.inplace_predict(X[: args.tick]), 200, 20)
        print(
            f"  threads {threads}: {full * 1e3:9.2f} ms   {len(X) / full / 1e6:7.3f} Mrows/s   "
            f"{args.tick}-row batch {tick * 1e6:8.1f} us"
        )

    model = load_tree_model(args.native_model.with_suffix(".stm"))
    rows = X[:: len(X) // args.python_rows][: args.python_rows].tolist()
    secs = median_seconds(lambda: model.predict_proba(rows), 3, 1)
    print(f"pure-Python reference ({len(rows)} rows): {len(rows) / secs / 1e6:.4f} Mrows/s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
