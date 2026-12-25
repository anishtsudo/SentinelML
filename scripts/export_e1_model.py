#!/usr/bin/env python3
"""Train the E1 logistic regression on materialised data and export it to .slm.

Produces the real model artifact the C++ inference engine serves. Mirrors the E1
run (deterministic stride subsample of the train split, standardised, binary
benign-vs-attack). Output goes to the git-ignored ``models/`` directory.

    PYTHONPATH=src python scripts/export_e1_model.py \\
        data/processed/cicids2017_improved models/cicids2017_e1_logreg.slm
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from sentinelml.experiments.e1 import _subsample
from sentinelml.models.dataset import load_split, to_binary
from sentinelml.models.export import export_linear_model
from sentinelml.models.linear import LogisticRegression


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", type=Path, help="materialised split directory")
    parser.add_argument("model_path", type=Path, help="destination .slm path")
    parser.add_argument("--max-train-rows", type=int, default=40000)
    parser.add_argument("--iters", type=int, default=300)
    parser.add_argument("--lr", type=float, default=0.5)
    parser.add_argument("--l2", type=float, default=0.0)
    args = parser.parse_args(argv)

    train = _subsample(load_split(args.out_dir, "train"), args.max_train_rows)
    y = to_binary(train.y)
    model = LogisticRegression(learning_rate=args.lr, n_iterations=args.iters, l2=args.l2).fit(
        train.X, y
    )
    args.model_path.parent.mkdir(parents=True, exist_ok=True)
    export_linear_model(model, args.model_path)
    size = args.model_path.stat().st_size
    print(
        f"trained on {train.n_rows} rows, {model.n_features_} features; "
        f"classes {model.classes_}; wrote {args.model_path} ({size} bytes)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
